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
    let pair = [
        LocalEndpoint::primary(ep("r0", "m", 0)),
        LocalEndpoint::primary(ep("r1", "m", 5)),
    ];
    let pick = |t| {
        pick_upstream_with_health(&pair, "m", &h, &[], None, t)
            .unwrap()
            .upstream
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

fn sticky(id: &str) -> LocalEndpoint {
    LocalEndpoint::primary(Upstream {
        sticky: true,
        ..ep(id, "m", 0)
    })
}
#[test]
fn sticky_rendezvous_pins() {
    let h = UpstreamHealth::default();
    let now = Instant::now();
    let replicas = ["rep-0", "rep-1", "rep-2"].map(sticky);
    let reversed = ["rep-2", "rep-1", "rep-0"].map(sticky);
    let pick = |eps: &[LocalEndpoint], key: &str| {
        pick_upstream_with_health(eps, "m", &h, &[], Some(key), now)
            .unwrap()
            .upstream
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
    let warm = replicas
        .iter()
        .find(|u| u.upstream.instance_id == primary)
        .unwrap();
    warm.upstream.in_flight.store(STICKY_OVERLOAD_SKEW, SeqCst);
    assert_eq!(pinned(), primary);
    warm.upstream
        .in_flight
        .store(STICKY_OVERLOAD_SKEW + 1, SeqCst);
    let spilled = pinned();
    assert_ne!(spilled, primary);
    for _ in 0..10 {
        assert_eq!(pinned(), spilled);
    }
    warm.upstream.in_flight.store(0, SeqCst);
    let policy = RetryPolicy {
        unhealthy_threshold: 1,
        cooldown: Duration::from_secs(60),
        ..Default::default()
    };
    h.record_failure(&primary, &policy, now);
    assert_eq!(pinned(), spilled);
}

async fn selected(
    eps: &[LocalEndpoint],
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
    let eps = [
        LocalEndpoint::primary(ep("busy", "m", 3)),
        LocalEndpoint::primary(ep("idle", "m", 1)),
    ];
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
    let pair = [
        LocalEndpoint::primary(ep("busy", "a", 3)),
        LocalEndpoint::primary(ep("idle", "a", 0)),
    ];
    let names = [
        LocalEndpoint::primary(ep("x", "a", 0)),
        LocalEndpoint::primary(ep("y", "b", 0)),
    ];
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
        assert_eq!(chosen.map(|u| u.upstream.instance_id.as_str()), id);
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
    let both = [
        LocalEndpoint::primary(file_asr),
        LocalEndpoint::primary(live_voice.clone()),
    ];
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
            &[LocalEndpoint::primary(live_voice)],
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
    realtime: bool,
}

impl RouteTable for StubRoutes {
    fn settings(&self) -> BoxFuture<'_, DesiredSettings> {
        let realtime = self.realtime;
        Box::pin(async move {
            DesiredSettings {
                realtime,
                ..DesiredSettings::default()
            }
        })
    }
    fn subscribe_settings(&self) -> watch::Receiver<DesiredSettings> {
        watch::channel(DesiredSettings {
            realtime: self.realtime,
            ..DesiredSettings::default()
        })
        .1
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
        realtime: false,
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

fn live_upstream(id: &str, name: &str, addr: &str) -> Upstream {
    let mut u = ep(id, name, 0);
    u.workload = "live".into();
    u.authority = addr.into();
    u.model_card = Some(json!({
        "id": name, "object": "model", "owned_by": "tessera", "created": 1700,
        "chat": true, "tools": true, "reasoning": true, "guided": true,
        "context_length": 32768, "max_model_len": 32768, "slots": 4,
        "kv_cache_tokens": 65536, "default_sampling": {"temperature": 0.7},
        "default_reasoning_effort": "medium", "default_thinking_budget": 1024,
        "vision": true, "vision_model": "qv", "audio": true, "audio_model": "qa",
        "realtime": true, "conversation": true, "transcribe": true,
        "stream_asr_model": "nemotron_asr_stream", "stream_asr_sample_rate": 16000,
        "stream_asr_frame_ms": 80, "vad": "silero_vad",
        "speech": true, "speech_model": "drama-3", "sample_rate": 24000, "codebooks": 8,
    }));
    u
}

async fn spawn_echo(tag: &'static str) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| async move {
                    let uri = req.uri().to_string();
                    let cl = req
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let raw = req.into_body().collect().await.unwrap().to_bytes();
                    let payload = json!({"tag": tag, "uri": uri, "cl": cl, "body": String::from_utf8_lossy(&raw)});
                    Ok::<_, Infallible>(json_response(StatusCode::OK, &payload))
                });
                let _ = auto::Builder::new(TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });
    (addr, handle)
}

fn proxy_ctx(endpoints: Vec<Upstream>, realtime: bool) -> ProxyContext {
    let routes = Arc::new(StubRoutes {
        endpoints,
        router: None,
        realtime,
    });
    ProxyContext::with_route_table(routes, None, MetricsStore::new(), IdleTracker::new())
}

fn get_req(uri: &str) -> Request<ProxyBody> {
    Request::get(uri).body(full_body(Bytes::new())).unwrap()
}

fn json_req(path: &str, body: Value) -> Request<ProxyBody> {
    let raw = body.to_string();
    Request::post(path)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, raw.len().to_string())
        .body(full_body(Bytes::from(raw)))
        .unwrap()
}

fn ws_req(uri: &str) -> Request<ProxyBody> {
    Request::get(uri)
        .header(UPGRADE, "websocket")
        .body(full_body(Bytes::new()))
        .unwrap()
}

fn mp_req(model: Option<&str>) -> Request<ProxyBody> {
    let mut s = String::from(
        "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRAW_WAV\r\n",
    );
    if let Some(m) = model {
        s.push_str(&format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{m}\r\n"
        ));
    }
    s.push_str("--b--\r\n");
    Request::post("/v1/audio/transcriptions")
        .header(CONTENT_TYPE, "multipart/form-data; boundary=b")
        .header(CONTENT_LENGTH, s.len().to_string())
        .body(full_body(Bytes::from(s)))
        .unwrap()
}

async fn send_req(ctx: &ProxyContext, req: Request<ProxyBody>) -> (StatusCode, Value) {
    let resp = handle_request(ctx.clone(), ([127, 0, 0, 1], 12345).into(), req).await;
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn companion_cards() {
    let r0 = live_upstream("live-0", "qwen4-35b-a3b-live", "127.0.0.1:9");
    let r1 = live_upstream("live-1", "qwen4-35b-a3b-live", "127.0.0.1:10");
    let eff = effective_endpoints(vec![r0.clone(), r1.clone()]);
    assert_eq!(
        eff.iter()
            .filter(|e| e.upstream.model_name == "drama-3")
            .count(),
        2
    );

    let ctx = proxy_ctx(vec![r0, r1], false);
    let (st, list) = send_req(&ctx, get_req("/v1/models")).await;
    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        (st, ids),
        (
            StatusCode::OK,
            vec![
                "qwen4-35b-a3b-live",
                "qwen4-35b-a3b",
                "nemotron-3.5-asr-0.6b",
                "drama-3"
            ]
        )
    );

    let (st, llm) = send_req(&ctx, get_req("/v1/models/qwen4-35b-a3b")).await;
    assert_eq!(
        (st, &llm["kindling_workload"]),
        (StatusCode::OK, &json!("llm"))
    );
    for k in "chat tools reasoning guided context_length max_model_len slots kv_cache_tokens default_sampling default_reasoning_effort default_thinking_budget vision vision_model audio audio_model object owned_by created".split(' ') {
        assert!(llm.get(k).is_some(), "missing {k}");
    }
    for k in "realtime conversation transcribe speech stream_asr_model stream_asr_sample_rate speech_model sample_rate codebooks vad".split(' ') {
        assert!(llm.get(k).is_none(), "unexpected {k}");
    }

    let (st, stt) = send_req(&ctx, get_req("/v1/models/nemotron-3.5-asr-0.6b")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(stt["kindling_workload"], "transcribe");
    assert_eq!(
        (&stt["realtime"], &stt["transcribe"], &stt["vad"]),
        (&json!(true), &json!(true), &json!("silero_vad"))
    );
    assert_eq!(
        (&stt["stream_asr_model"], &stt["stream_asr_frame_ms"]),
        (&json!("nemotron_asr_stream"), &json!(80))
    );
    assert!(stt.get("conversation").is_none() && stt.get("speech").is_none());

    let (st, tts) = send_req(&ctx, get_req("/v1/models/drama-3")).await;
    assert_eq!(
        (st, &tts["kindling_workload"], &tts["speech"]),
        (StatusCode::OK, &json!("speech"), &json!(true))
    );
    assert_eq!(
        (&tts["speech_model"], &tts["sample_rate"], &tts["codebooks"]),
        (&json!("drama-3"), &json!(24000), &json!(8))
    );
    assert!(tts.get("realtime").is_none() && tts.get("chat").is_none());

    // Non-`-live` names get `-llm`, custom ASR passes through.
    let mut custom = live_upstream("c", "voice", "127.0.0.1:9");
    custom.model_card = Some(
        json!({"realtime": true, "stream_asr_model": "my-asr", "speech": true, "speech_model": "voice"}),
    );
    let mut edge = live_upstream("e", "-live", "127.0.0.1:9");
    edge.model_card = Some(json!({"realtime": true, "stream_asr_model": ""}));
    let names: Vec<String> = effective_endpoints(vec![custom, edge])
        .into_iter()
        .map(|e| e.upstream.model_name)
        .collect();
    assert_eq!(
        names,
        vec!["voice", "-live", "voice-llm", "my-asr", "-live-llm"]
    );
}

#[tokio::test]
async fn companion_precedence() {
    let (live_addr, live_srv) = spawn_echo("live").await;
    let (ded_addr, ded_srv) = spawn_echo("dedicated").await;
    let live = live_upstream("live-0", "qwen4-35b-a3b-live", &live_addr);
    let mk = |id, name, wl, card| {
        let mut u = ep(id, name, 0);
        u.workload = wl;
        u.authority = ded_addr.clone();
        u.model_card = Some(card);
        u
    };
    let eps = vec![
        live,
        mk(
            "llm-0",
            "qwen4-35b-a3b",
            "llm".into(),
            json!({"owned_by": "ded-llm"}),
        ),
        mk(
            "tts-0",
            "drama-3",
            "speech".into(),
            json!({"owned_by": "ded-tts", "speech": true}),
        ),
        mk(
            "asr-0",
            "nemotron-3.5-asr-0.6b",
            "transcribe".into(),
            json!({"owned_by": "ded-asr", "realtime": true}),
        ),
    ];
    let ctx = proxy_ctx(eps, true);
    for (id, owner) in [
        ("qwen4-35b-a3b", "ded-llm"),
        ("drama-3", "ded-tts"),
        ("nemotron-3.5-asr-0.6b", "ded-asr"),
    ] {
        let (st, card) = send_req(&ctx, get_req(&format!("/v1/models/{id}"))).await;
        assert_eq!(
            (st, card["owned_by"].as_str()),
            (StatusCode::OK, Some(owner))
        );
    }
    let (st, echo) = send_req(
        &ctx,
        json_req("/v1/chat/completions", json!({"model": "qwen4-35b-a3b"})),
    )
    .await;
    let body: Value = serde_json::from_str(echo["body"].as_str().unwrap()).unwrap();
    assert_eq!(
        (st, &echo["tag"], &body["model"]),
        (StatusCode::OK, &json!("dedicated"), &json!("qwen4-35b-a3b"))
    );
    live_srv.abort();
    ded_srv.abort();
}

#[tokio::test]
async fn companion_gating() {
    let (addr, srv) = spawn_echo("live").await;
    let live = live_upstream("live-0", "qwen4-35b-a3b-live", &addr);
    let ctx = proxy_ctx(vec![live.clone()], true);

    // Allowed companion routes and no-model fallbacks return 200.
    for req in [
        json_req("/v1/chat/completions", json!({"model": "qwen4-35b-a3b"})),
        json_req("/v1/completions", json!({"model": "qwen4-35b-a3b"})),
        json_req("/v1/responses", json!({"model": "qwen4-35b-a3b"})),
        json_req("/v1/messages", json!({"model": "qwen4-35b-a3b"})),
        json_req("/tokenize", json!({"model": "qwen4-35b-a3b"})),
        mp_req(Some("nemotron-3.5-asr-0.6b")),
        json_req("/v1/audio/speech", json!({"model": "drama-3"})),
        get_req("/v1/audio/voices?model=drama-3"),
        get_req("/v1/audio/voices/v1?model=drama-3"),
        ws_req("/v1/realtime?model=nemotron-3.5-asr-0.6b&intent=transcription"),
        json_req("/v1/chat/completions", json!({"messages": []})),
        mp_req(None),
        json_req("/v1/audio/speech", json!({"input": "hi"})),
        get_req("/v1/audio/voices"),
        ws_req("/v1/realtime?intent=transcription"),
    ] {
        assert_eq!(send_req(&ctx, req).await.0, StatusCode::OK);
    }

    // Cross-workload companion requests return 404.
    for req in [
        mp_req(Some("qwen4-35b-a3b")),
        json_req("/v1/audio/speech", json!({"model": "qwen4-35b-a3b"})),
        get_req("/v1/audio/voices?model=qwen4-35b-a3b"),
        ws_req("/v1/realtime?model=qwen4-35b-a3b&intent=transcription"),
        json_req(
            "/v1/chat/completions",
            json!({"model": "nemotron-3.5-asr-0.6b"}),
        ),
        json_req(
            "/v1/audio/speech",
            json!({"model": "nemotron-3.5-asr-0.6b"}),
        ),
        ws_req("/v1/realtime?model=nemotron-3.5-asr-0.6b&intent=conversation"),
        json_req("/v1/chat/completions", json!({"model": "drama-3"})),
        mp_req(Some("drama-3")),
        ws_req("/v1/realtime?model=drama-3&intent=transcription"),
    ] {
        assert_eq!(send_req(&ctx, req).await.0, StatusCode::NOT_FOUND);
    }

    // Dedicated streaming ASR stays default for no-model realtime transcription.
    let (asr_addr, asr_srv) = spawn_echo("dedicated-asr").await;
    let mut dedicated = ep("asr-0", "parakeet", 0);
    dedicated.workload = "transcribe".into();
    dedicated.authority = asr_addr;
    dedicated.model_card = Some(json!({"realtime": true}));
    let ctx2 = proxy_ctx(vec![live, dedicated], true);
    let (st, echo) = send_req(&ctx2, ws_req("/v1/realtime?intent=transcription")).await;
    assert_eq!(
        (st, &echo["tag"]),
        (StatusCode::OK, &json!("dedicated-asr"))
    );
    srv.abort();
    asr_srv.abort();
}

#[tokio::test]
async fn companion_rewrites() {
    let (addr, srv) = spawn_echo("live").await;
    let ctx = proxy_ctx(
        vec![live_upstream("live-0", "qwen4-35b-a3b-live", &addr)],
        true,
    );

    // JSON rewrite updates `model` and `Content-Length`.
    let (st, echo) = send_req(
        &ctx,
        json_req(
            "/v1/chat/completions",
            json!({"model": "qwen4-35b-a3b", "messages": []}),
        ),
    )
    .await;
    let body = echo["body"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(body).unwrap();
    assert_eq!(
        (st, &parsed["model"], &echo["cl"]),
        (
            StatusCode::OK,
            &json!("qwen4-35b-a3b-live"),
            &json!(body.len().to_string())
        )
    );

    // Multipart rewrite preserves file part and updates `Content-Length`.
    let (st, echo) = send_req(&ctx, mp_req(Some("nemotron-3.5-asr-0.6b"))).await;
    let mp_body = echo["body"].as_str().unwrap();
    assert_eq!(
        (st, &echo["cl"]),
        (StatusCode::OK, &json!(mp_body.len().to_string()))
    );
    assert!(
        mp_body.contains("RAW_WAV")
            && mp_body.contains("qwen4-35b-a3b-live")
            && !mp_body.contains("nemotron-3.5-asr-0.6b")
    );

    // Query `?model=` rewrites on voices and realtime.
    let del = Request::delete("/v1/audio/voices/alice?model=drama-3&force=1")
        .body(full_body(Bytes::new()))
        .unwrap();
    assert_eq!(
        send_req(&ctx, del).await.1["uri"],
        "/v1/audio/voices/alice?model=qwen4-35b-a3b-live&force=1"
    );
    for uri in [
        "/v1/realtime?model=nemotron-3.5-asr-0.6b&intent=transcription",
        "/v1/realtime?model=nemotron-3.5-asr-0.6b",
    ] {
        assert_eq!(
            send_req(&ctx, ws_req(uri)).await.1["uri"],
            "/v1/realtime?model=qwen4-35b-a3b-live&intent=transcription"
        );
    }
    srv.abort();
}
