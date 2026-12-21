use super::*;
use serde_json::json;
use std::sync::atomic::Ordering::SeqCst;
fn ep(id: &str, model: &str, load: usize) -> Upstream {
    Upstream {
        instance_id: id.into(),
        model_name: model.into(),
        workload: "llm".into(),
        authority: format!("{id}:8080"),
        bearer: String::new(),
        model_card: None,
        in_flight: Arc::new(AtomicUsize::new(load)),
        meter: true,
        sticky: false,
    }
}
#[test]
fn advertised_route_matching() {
    let invalid = ["/health", "/v1/models", "/v1/realtime", "/bad/../path"];
    let mut u = ep("inst-rerank", "bge-reranker", 0);
    u.workload = "rerank".into();
    u.authority = "127.0.0.1:9999".into();
    u.bearer = "tok".into();
    let mut routes = vec!["/v1/rerank"];
    routes.extend(invalid);
    u.model_card = Some(json!({"routes":routes}));
    for path in ["/v1/rerank", "/v1/rerank/batch"] {
        assert_eq!(advertised_route(&u, path).as_deref(), Some("/v1/rerank"));
    }
    for path in invalid.into_iter().chain(["/v1/reranker"]) {
        assert_eq!(advertised_route(&u, path), None);
    }
}

#[test]
fn cooldown_fails_open() {
    let h = UpstreamHealth::default();
    let policy = RetryPolicy {
        unhealthy_threshold: 2,
        cooldown: Duration::from_secs(30),
        ..Default::default()
    };
    let start = Instant::now();
    let pair = [ep("r0", "m", 0), ep("r1", "m", 5)];
    let pick = |t| {
        pick_upstream_with_health(&pair, "m", &h, &[], None, t)
            .unwrap()
            .instance_id
            .as_str()
    };
    for (healthy, id) in [(true, "r0"), (false, "r1")] {
        h.record_failure("r0", &policy, start);
        assert_eq!(h.is_healthy("r0", start), healthy);
        assert_eq!(pick(start), id);
    }
    let later = start + Duration::from_secs(5);
    for _ in 0..2 {
        h.record_failure("r1", &policy, later);
    }
    assert_eq!(pick(later), "r0");
    assert!(h.is_healthy("r0", start + Duration::from_secs(31)));
    h.record_success("r1");
    assert!(h.is_healthy("r1", later));
}

fn sticky(id: &str) -> Upstream {
    Upstream {
        sticky: true,
        ..ep(id, "m", 0)
    }
}
#[test]
fn sticky_rendezvous_pins() {
    let h = UpstreamHealth::default();
    let now = Instant::now();
    let replicas = ["rep-0", "rep-1", "rep-2"].map(sticky);
    let reversed = ["rep-2", "rep-1", "rep-0"].map(sticky);
    let pick = |eps: &[Upstream], key: &str| {
        pick_upstream_with_health(eps, "m", &h, &[], Some(key), now)
            .unwrap()
            .instance_id
            .clone()
    };
    let key = "hdr:sess-42";
    let pinned = || pick(&replicas, key);
    let primary = pinned();
    for _ in 0..25 {
        assert_eq!(pinned(), primary);
        assert_eq!(pick(&reversed, key), primary);
    }
    let seen: std::collections::HashSet<_> = (0..40)
        .map(|i| pick(&replicas, &format!("hdr:session-{i}")))
        .collect();
    assert_eq!(seen.len(), 3);
    let warm = replicas.iter().find(|u| u.instance_id == primary).unwrap();
    warm.in_flight.store(STICKY_OVERLOAD_SKEW, SeqCst);
    assert_eq!(pinned(), primary);
    warm.in_flight.store(STICKY_OVERLOAD_SKEW + 1, SeqCst);
    let spilled = pinned();
    assert_ne!(spilled, primary);
    for _ in 0..10 {
        assert_eq!(pinned(), spilled);
    }
    warm.in_flight.store(0, SeqCst);
    let policy = RetryPolicy {
        unhealthy_threshold: 1,
        cooldown: Duration::from_secs(60),
        ..Default::default()
    };
    h.record_failure(&primary, &policy, now);
    assert_eq!(pinned(), spilled);
}

async fn selected(
    eps: &[Upstream],
    h: &UpstreamHealth,
    path: &str,
    req: Request<ProxyBody>,
) -> String {
    let (parts, body) = req.into_parts();
    let limit = DEFAULT_MAX_MULTIPART_BODY_BYTES;
    let target = select_target(&parts, body, path, eps, &[], None, h, limit)
        .await
        .ok()
        .unwrap();
    target.target.instance_id.unwrap()
}

#[tokio::test]
async fn sticky_keeps_replica() {
    let eps = ["r0", "r1", "r2"].map(sticky);
    let h = UpstreamHealth::default();
    for (path, [a, b]) in chat_pairs() {
        let pick = |req| selected(&eps, &h, path, req);
        assert_eq!(pick(a).await, pick(b).await);
    }
}

#[tokio::test]
async fn prefers_least_busy() {
    let eps = [ep("busy", "m", 3), ep("idle", "m", 1)];
    let h = UpstreamHealth::default();
    for _ in 0..20 {
        let body = full_body(Bytes::from_static(br#"{"model":"m"}"#));
        let req = Request::builder().method(Method::POST).body(body).unwrap();
        assert_eq!(
            selected(&eps, &h, "/v1/chat/completions", req).await,
            "idle"
        );
    }
}

#[test]
fn resolves_replica_names() {
    let h = UpstreamHealth::default();
    let now = Instant::now();
    let pair = [ep("busy", "a", 3), ep("idle", "a", 0)];
    let names = [ep("x", "a", 0), ep("y", "b", 0)];
    let a = Some("a");
    let b = Some("b");
    for (eps, model, id) in [
        (&pair[..], None, Some("idle")),
        (&pair, a, Some("idle")),
        (&pair, b, None),
        (&names, None, None),
        (&names, b, Some("y")),
        (&[], None, None),
    ] {
        let chosen = resolve_local(eps, model, &h, None, now);
        assert_eq!(chosen.map(|u| u.instance_id.as_str()), id);
    }
}

#[test]
fn sse_content_type_detection() {
    let mut h = HeaderMap::new();
    assert!(!is_sse_content_type(&h));
    for (mime, want) in [
        ("application/json", false),
        ("text/event-stream", true),
        ("Text/Event-Stream; charset=utf-8", true),
    ] {
        h.insert(CONTENT_TYPE, HeaderValue::from_static(mime));
        assert_eq!(is_sse_content_type(&h), want);
    }
}

#[tokio::test]
async fn live_routes() {
    let mut live_voice = ep("live-0", "voice", 0);
    live_voice.workload = "live".into();
    live_voice.model_card = Some(json!({"realtime": true, "conversation": true, "speech": true}));
    let mut live_text = ep("live-1", "quiet", 0);
    live_text.workload = "live".into();
    live_text.model_card = Some(json!({"realtime": true, "conversation": true}));
    let mut file_asr = ep("asr-0", "whisper", 0);
    file_asr.workload = "transcribe".into();

    assert!(serves_route(&live_voice, "llm", "/v1/chat/completions"));
    assert!(serves_route(
        &live_voice,
        "transcribe",
        "/v1/audio/transcriptions"
    ));
    assert!(serves_route(&live_voice, "speech", "/v1/audio/speech"));
    assert!(!serves_route(
        &live_voice,
        "image",
        "/v1/images/generations"
    ));
    assert!(serves_route(
        &live_text,
        "transcribe",
        "/v1/audio/transcriptions"
    ));
    assert!(!serves_route(&live_text, "speech", "/v1/audio/speech"));

    let card = endpoint_card(live_voice.clone());
    assert_eq!(
        (&card["id"], &card["transcribe"], &card["speech"]),
        (&json!("voice"), &json!(true), &json!(true))
    );

    // Unlabeled transcription prefers file models. Named requests pick live.
    let h = UpstreamHealth::default();
    let both = [file_asr, live_voice.clone()];
    let multipart = |body: &'static [u8]| {
        Request::post("/v1/audio/transcriptions")
            .header(CONTENT_TYPE, "multipart/form-data; boundary=b")
            .body(full_body(Bytes::from_static(body)))
            .unwrap()
    };
    let no_model = b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nwav\r\n--b--\r\n";
    let named_live = b"--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nvoice\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nwav\r\n--b--\r\n";
    assert_eq!(
        selected(&both, &h, "/v1/audio/transcriptions", multipart(no_model)).await,
        "asr-0"
    );
    assert_eq!(
        selected(&both, &h, "/v1/audio/transcriptions", multipart(named_live)).await,
        "live-0"
    );
    assert_eq!(
        selected(
            &[live_voice],
            &h,
            "/v1/audio/transcriptions",
            multipart(no_model)
        )
        .await,
        "live-0"
    );

    // Remote live routes serve chat, transcription, and advertised speech.
    let route = |speech: bool| RouterRoute {
        model: "voice".into(),
        workload: "live".into(),
        realtime: false,
        speech,
        addr: "10.0.0.2:8080".into(),
        machine_id: "m2".into(),
    };
    assert!(remote_serves_workload(&route(true), "llm"));
    assert!(remote_serves_workload(&route(true), "transcribe"));
    assert!(remote_serves_workload(&route(true), "speech"));
    assert!(!remote_serves_workload(&route(false), "speech"));
    assert!(remote_serves_workload(&route(false), "transcribe"));

    // Card-advertised capabilities work regardless of primary workload.
    let mut multi = ep("omni-0", "omni", 0);
    multi.workload = "llm".into();
    multi.model_card = Some(json!({"transcribe": true, "speech": true}));
    let caps = ModelCapabilities::from_upstream(&multi);
    assert!(caps.llm && caps.transcribe && caps.speech && !caps.conversation);
    assert!(serves_route(
        &multi,
        "transcribe",
        "/v1/audio/transcriptions"
    ));
    assert!(serves_route(&multi, "speech", "/v1/audio/speech"));
}

#[test]
fn card_preserves_metadata() {
    let mut u = ep("llm-0", "served-name", 0);
    u.model_card = Some(json!({
        "id": "engine-internal",
        "object": "model",
        "max_model_len": 32768,
        "context_length": 32768,
        "default_sampling": {"temperature": 0.7, "top_p": 0.9},
        "tools": true,
        "reasoning": true,
        "embed": true,
        "embedding_dimensions": 1024,
        "image_sizes": ["1024x1024", "512x512"],
    }));
    let card = endpoint_card(u);
    assert_eq!(card["id"], "served-name");
    assert_eq!(card["kindling_workload"], "llm");
    assert_eq!(card["max_model_len"], 32768);
    assert_eq!(card["context_length"], 32768);
    assert_eq!(
        card["default_sampling"],
        json!({"temperature": 0.7, "top_p": 0.9})
    );
    assert_eq!(card["tools"], true);
    assert_eq!(card["reasoning"], true);
    assert_eq!(card["embed"], true);
    assert_eq!(card["embedding_dimensions"], 1024);
    assert_eq!(card["image_sizes"], json!(["1024x1024", "512x512"]));
}

struct StubRoutes {
    endpoints: Vec<Upstream>,
    router: Option<RouterSpec>,
}

impl RouteTable for StubRoutes {
    fn settings(&self) -> BoxFuture<'_, DesiredSettings> {
        Box::pin(async { DesiredSettings::default() })
    }
    fn subscribe_settings(&self) -> watch::Receiver<DesiredSettings> {
        watch::channel(DesiredSettings::default()).1
    }
    fn decoded_api_keys(&self) -> BoxFuture<'_, Vec<DecodedApiKey>> {
        Box::pin(async { Vec::new() })
    }
    fn endpoints(&self) -> BoxFuture<'_, Vec<Upstream>> {
        let eps = self.endpoints.clone();
        Box::pin(async move { eps })
    }
    fn router(&self) -> BoxFuture<'_, Option<RouterSpec>> {
        let r = self.router.clone();
        Box::pin(async move { r })
    }
    fn health_instances(&self) -> BoxFuture<'_, Vec<HealthInstance>> {
        Box::pin(async { Vec::new() })
    }
    fn set_proxy_error(&self, _: Option<String>) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}

#[tokio::test]
async fn remote_model_lookup() {
    let remote = RouterRoute {
        model: "org/remote-voice".into(),
        workload: "live".into(),
        realtime: true,
        speech: true,
        addr: "10.0.0.2:8080".into(),
        machine_id: "m2".into(),
    };
    let shadow = RouterRoute {
        model: "local-llm".into(),
        workload: "llm".into(),
        realtime: false,
        speech: false,
        addr: "10.0.0.3:8080".into(),
        machine_id: "m3".into(),
    };
    let mut local = ep("local-0", "local-llm", 0);
    local.model_card = Some(json!({"object": "model", "max_model_len": 16384}));
    let routes = Arc::new(StubRoutes {
        endpoints: vec![local],
        router: Some(RouterSpec {
            key: "k".into(),
            routes: vec![remote, shadow],
        }),
    });
    let ctx = ProxyContext::with_route_table(routes, None, MetricsStore::new(), IdleTracker::new());
    let peer: SocketAddr = ([127, 0, 0, 1], 12345).into();
    let get = |uri: &'static str, forwarded: bool| {
        let ctx = ctx.clone();
        async move {
            let mut b = Request::get(uri);
            if forwarded {
                b = b.header(HEADER_FORWARDED, "1");
            }
            let req = b.body(full_body(Bytes::new())).unwrap();
            let resp = handle_request(ctx, peer, req).await;
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap())
        }
    };

    let want = json!({
        "id": "org/remote-voice",
        "object": "model",
        "owned_by": "kindling",
        "kindling_machine": "m2",
        "kindling_workload": "live",
        "transcribe": true,
        "speech": true,
    });
    let (st, body) = get("/v1/models/org%2Fremote-voice", false).await;
    assert_eq!((st, body), (StatusCode::OK, want.clone()));

    let (st, _) = get("/v1/models/org%2Fremote-voice", true).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let (st, list) = get("/v1/models", false).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list["data"][1], want);

    // Local endpoint takes precedence over a colliding remote route.
    let (st, body) = get("/v1/models/local-llm", false).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["max_model_len"], 16384);
    assert!(body.get("kindling_machine").is_none());

    let (st, _) = get("/v1/models/local-llm", true).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = get("/v1/models/missing", false).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

pub fn chat_pairs() -> Vec<(&'static str, [Request<ProxyBody>; 2])> {
    vec![
        (
            "/v1/chat/completions",
            None,
            json!({
                "model": "m",
                "messages": [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": "Summarize RFC 9110."}
                ]
            }),
            json!({
                "model": "m",
                "messages": [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": "Summarize RFC 9110."},
                    {"role": "assistant", "content": "RFC 9110 defines HTTP semantics."},
                    {"role": "user", "content": "And the caching headers?"}
                ]
            }),
        ),
        (
            "/v1/messages",
            None,
            json!({
                "model": "m",
                "system": "Be brief.",
                "messages": [{"role": "user", "content": "Explain KV cache."}]
            }),
            json!({
                "model": "m",
                "system": "Be brief.",
                "messages": [
                    {"role": "user", "content": "Explain KV cache."},
                    {"role": "assistant", "content": "KV cache stores past keys and values."},
                    {"role": "user", "content": "How does prefix caching work?"}
                ]
            }),
        ),
        (
            "/v1/responses",
            None,
            json!({"model": "m", "prompt_cache_key": "agent-thread-9", "input": "turn 1"}),
            json!({"model": "m", "prompt_cache_key": "agent-thread-9", "input": "completely different turn 2"}),
        ),
        (
            "/v1/chat/completions",
            Some("sess-abc"),
            json!({"model": "m", "messages": [{"role": "user", "content": "first"}]}),
            json!({"model": "m", "messages": [{"role": "user", "content": "unrelated"}]}),
        ),
    ]
.into_iter().map(|(path,session,a,b)|{
 let pair=[a,b].map(|body|{
 let mut req=Request::post(path).header(CONTENT_TYPE,"application/json");
 if let Some(id)=session {req=req.header("x-session-id",id);}
 req.body(full_body(body.to_string().into())).unwrap()
 });
 (path,pair)
 }).collect()
}
