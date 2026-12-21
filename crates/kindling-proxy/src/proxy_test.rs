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

fn up(id: &str, name: &str, wl: &str, addr: &str, card: Option<Value>) -> Upstream {
    Upstream {
        workload: wl.into(),
        authority: addr.into(),
        model_card: card,
        ..ep(id, name, 0)
    }
}

fn rr(m: &str, wl: &str, rt: bool, sp: bool, addr: &str, mid: &str) -> RouterRoute {
    RouterRoute {
        model: m.into(),
        workload: wl.into(),
        realtime: rt,
        speech: sp,
        addr: addr.into(),
        machine_id: mid.into(),
    }
}

#[tokio::test]
async fn live_routes() {
    let lv_card = json!({"realtime": true, "conversation": true, "speech": true});
    let lt_card = json!({"realtime": true, "conversation": true});
    let live_voice = up("live-0", "voice", "live", "live-0:8080", Some(lv_card));
    let live_text = up("live-1", "quiet", "live", "live-1:8080", Some(lt_card));
    let file_asr = up("asr-0", "whisper", "transcribe", "asr-0:8080", None);

    for (u, wl, path, want) in [
        (&live_voice, "llm", "/v1/chat/completions", true),
        (&live_voice, "transcribe", "/v1/audio/transcriptions", true),
        (&live_voice, "speech", "/v1/audio/speech", true),
        (&live_voice, "image", "/v1/images/generations", false),
        (&live_text, "transcribe", "/v1/audio/transcriptions", true),
        (&live_text, "speech", "/v1/audio/speech", false),
    ] {
        assert_eq!(serves_route(u, wl, path), want);
    }

    let card = endpoint_card(live_voice.clone());
    assert_eq!(card["id"], "voice");
    assert_eq!(
        (&card["transcribe"], &card["speech"]),
        (&json!(true), &json!(true))
    );

    // Unlabeled transcription prefers file models. Named requests pick live.
    let h = UpstreamHealth::default();
    let both = [
        LocalEndpoint::primary(file_asr),
        LocalEndpoint::primary(live_voice.clone()),
    ];
    let p = "/v1/audio/transcriptions";
    assert_eq!(
        selected(&both, &h, p, mp_req(p, b"wav", None)).await,
        "asr-0"
    );
    let named = mp_req(p, b"wav", Some("voice"));
    assert_eq!(selected(&both, &h, p, named).await, "live-0");
    let one = [LocalEndpoint::primary(live_voice)];
    assert_eq!(
        selected(&one, &h, p, mp_req(p, b"wav", None)).await,
        "live-0"
    );

    // Remote live routes serve chat, transcription, and advertised speech.
    for (sp, wl, want) in [
        (true, "llm", true),
        (true, "transcribe", true),
        (true, "speech", true),
        (false, "speech", false),
        (false, "transcribe", true),
    ] {
        let r = rr("voice", "live", false, sp, "10.0.0.2:8080", "m2");
        assert_eq!(remote_serves_workload(&r, wl), want);
    }

    // Card-advertised capabilities work regardless of primary workload.
    let mc = json!({"transcribe": true, "speech": true});
    let multi = up("omni-0", "omni", "llm", "omni-0:8080", Some(mc));
    let caps = ModelCapabilities::from_upstream(&multi);
    assert!(caps.llm && caps.transcribe && caps.speech && !caps.conversation);
    assert!(serves_route(&multi, "transcribe", p));
    assert!(serves_route(&multi, "speech", "/v1/audio/speech"));
}

#[test]
fn card_preserves_metadata() {
    let mut u = ep("llm-0", "served-name", 0);
    u.model_card = Some(json!({
        "id": "engine-internal", "object": "model",
        "max_model_len": 32768, "context_length": 32768,
        "default_sampling": {"temperature": 0.7, "top_p": 0.9},
        "tools": true, "reasoning": true, "embed": true,
        "embedding_dimensions": 1024, "image_sizes": ["1024x1024", "512x512"],
    }));
    let c = endpoint_card(u);
    let want = json!({
        "id": "served-name", "kindling_workload": "llm",
        "max_model_len": 32768, "context_length": 32768,
        "default_sampling": {"temperature": 0.7, "top_p": 0.9},
        "tools": true, "reasoning": true, "embed": true,
        "embedding_dimensions": 1024, "image_sizes": ["1024x1024", "512x512"],
    });
    for (k, v) in want.as_object().unwrap() {
        assert_eq!(&c[k], v);
    }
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
    let lc = json!({"object": "model", "max_model_len": 16384});
    let local = up("local-0", "local-llm", "llm", "local-0:8080", Some(lc));
    let r0 = rr(
        "org/remote-voice",
        "live",
        true,
        true,
        "10.0.0.2:8080",
        "m2",
    );
    let r1 = rr("local-llm", "llm", false, false, "10.0.0.3:8080", "m3");
    let router = Some(RouterSpec {
        key: "k".into(),
        routes: vec![r0, r1],
    });
    let ctx = route_ctx(vec![local], router, false);
    let get = |uri: &'static str, fwd: bool| {
        let mut req = get_req(uri);
        if fwd {
            req.headers_mut()
                .insert(HEADER_FORWARDED, HeaderValue::from_static("1"));
        }
        send(&ctx, req)
    };
    let want = json!({
        "id": "org/remote-voice", "object": "model", "owned_by": "kindling",
        "kindling_machine": "m2", "kindling_workload": "live",
        "transcribe": true, "speech": true,
    });
    let u = "/v1/models/org%2Fremote-voice";
    assert_eq!(get(u, false).await, (StatusCode::OK, want.clone()));
    assert_eq!(get(u, true).await.0, StatusCode::NOT_FOUND);
    let (st, list) = get("/v1/models", false).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list["data"].as_array().unwrap().len(), 2);
    assert_eq!(list["data"][1], want);

    // Local endpoint takes precedence over a colliding remote route.
    let (st, body) = get("/v1/models/local-llm", false).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["max_model_len"], 16384);
    assert!(body.get("kindling_machine").is_none());
    assert_eq!(get("/v1/models/local-llm", true).await.0, StatusCode::OK);
    assert_eq!(
        get("/v1/models/missing", false).await.0,
        StatusCode::NOT_FOUND
    );
}

pub fn chat_pairs() -> Vec<(&'static str, [Request<ProxyBody>; 2])> {
    let sys = json!({"role": "system", "content": "You are a concise assistant."});
    let usr = json!({"role": "user", "content": "Summarize RFC 9110."});
    let asst = json!({"role": "assistant", "content": "RFC 9110 defines HTTP semantics."});
    let q2 = json!({"role": "user", "content": "And the caching headers?"});
    let kv = json!({"role": "user", "content": "Explain KV cache."});
    let kva = json!({"role": "assistant", "content": "KV cache stores past keys and values."});
    let kv2 = json!({"role": "user", "content": "How does prefix caching work?"});
    let rows = [
        (
            "/v1/chat/completions",
            None,
            json!({"model": "m", "messages": [sys, usr]}),
            json!({"model": "m", "messages": [sys, usr, asst, q2]}),
        ),
        (
            "/v1/messages",
            None,
            json!({"model": "m", "system": "Be brief.", "messages": [kv]}),
            json!({"model": "m", "system": "Be brief.", "messages": [kv, kva, kv2]}),
        ),
        (
            "/v1/responses",
            None,
            json!({"model": "m", "prompt_cache_key": "agent-thread-9", "input": "turn 1"}),
            json!({"model": "m", "prompt_cache_key": "agent-thread-9", "input": "turn 2"}),
        ),
        (
            "/v1/chat/completions",
            Some("sess-abc"),
            json!({"model": "m", "messages": [{"role": "user", "content": "first"}]}),
            json!({"model": "m", "messages": [{"role": "user", "content": "unrelated"}]}),
        ),
    ];
    rows.into_iter()
        .map(|(path, session, a, b)| {
            let pair = [a, b].map(|body| {
                let mut req = json_req(path, body);
                if let Some(id) = session {
                    req.headers_mut()
                        .insert("x-session-id", HeaderValue::from_str(id).unwrap());
                }
                req
            });
            (path, pair)
        })
        .collect()
}

const LIVE: &str = "qwen4-35b-a3b-live";
const LLM: &str = "qwen4-35b-a3b";
const STT: &str = "nemotron-3.5-asr-0.6b";
const TTS: &str = "drama-3";

fn live_up(id: &str, name: &str, addr: &str) -> Upstream {
    let card = json!({
        "id": name, "object": "model", "owned_by": "tessera", "created": 1700,
        "chat": true, "tools": true, "reasoning": true, "guided": true,
        "context_length": 32768, "max_model_len": 32768, "slots": 4,
        "kv_cache_tokens": 65536, "default_sampling": {"temperature": 0.7},
        "default_reasoning_effort": "medium", "default_thinking_budget": 1024,
        "vision": true, "vision_model": "qv", "audio": true, "audio_model": "qa",
        "realtime": true, "conversation": true, "transcribe": true,
        "stream_asr_model": "nemotron_asr_stream", "stream_asr_sample_rate": 16000,
        "stream_asr_frame_ms": 80, "vad": "silero_vad",
        "speech": true, "speech_model": TTS, "sample_rate": 24000, "codebooks": 8,
    });
    up(id, name, "live", addr, Some(card))
}

async fn spawn_echo(tag: &'static str) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let h = tokio::spawn(async move {
        while let Ok((s, _)) = l.accept().await {
            tokio::spawn(async move {
                let svc = service_fn(move |mut req: Request<Incoming>| async move {
                    if tag == "503" {
                        return Ok::<_, Infallible>(empty_response(
                            StatusCode::SERVICE_UNAVAILABLE,
                        ));
                    }
                    let uri = req.uri().to_string();
                    if req.headers().contains_key(CONNECTION) && req.headers().contains_key(UPGRADE)
                    {
                        let up = hyper::upgrade::on(&mut req);
                        let key = req
                            .headers()
                            .get("sec-websocket-key")
                            .and_then(|v| v.to_str().ok());
                        let acc = match key {
                            Some("dGhlIHNhbXBsZSBub25jZQ==") => "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
                            _ => "bad",
                        };
                        tokio::spawn(async move {
                            let (Ok(io), mut h) = (up.await, [0u8; 6]) else {
                                return;
                            };
                            let mut io = TokioIo::new(io);
                            if io.read_exact(&mut h).await.is_ok()
                                && h[0] == 0x81
                                && h[1] & 0x80 != 0
                            {
                                let mut d = vec![0u8; (h[1] & 0x7f) as usize];
                                if io.read_exact(&mut d).await.is_ok() {
                                    for (i, b) in d.iter_mut().enumerate() {
                                        *b ^= h[2 + (i % 4)];
                                    }
                                    let out = [uri.as_bytes(), &d].concat();
                                    let frame = [&[0x81, out.len() as u8], out.as_slice()].concat();
                                    let _ = io.write_all(&frame).await;
                                }
                            }
                        });
                        let r = Response::builder()
                            .status(StatusCode::SWITCHING_PROTOCOLS)
                            .header(UPGRADE, "websocket")
                            .header(CONNECTION, "Upgrade")
                            .header(SEC_WEBSOCKET_ACCEPT, acc)
                            .body(full_body(Bytes::new()))
                            .unwrap();
                        return Ok::<_, Infallible>(r);
                    }
                    let (parts, body) = req.into_parts();
                    let hdr = |k| parts.headers.get(k).and_then(|v| v.to_str().ok());
                    let raw = body.collect().await.unwrap().to_bytes();
                    let p = json!({
                        "tag": tag, "uri": uri, "cl": hdr("content-length"),
                        "fwd": hdr(HEADER_FORWARDED), "body": String::from_utf8_lossy(&raw), "raw": raw.as_ref(),
                    });
                    Ok::<_, Infallible>(json_response(StatusCode::OK, &p))
                });
                let _ = auto::Builder::new(TokioExecutor::new())
                    .serve_connection_with_upgrades(TokioIo::new(s), svc)
                    .await;
            });
        }
    });
    (addr, h)
}

fn route_ctx(endpoints: Vec<Upstream>, router: Option<RouterSpec>, realtime: bool) -> ProxyContext {
    let r = Arc::new(StubRoutes {
        endpoints,
        router,
        realtime,
    });
    ProxyContext::with_route_table(r, None, MetricsStore::new(), IdleTracker::new())
}

fn get_req(u: &str) -> Request<ProxyBody> {
    Request::get(u).body(full_body(Bytes::new())).unwrap()
}
fn post_m(p: &str, m: &str) -> Request<ProxyBody> {
    json_req(p, json!({"model": m}))
}
fn ws_req(u: &str) -> Request<ProxyBody> {
    Request::get(u)
        .header(UPGRADE, "websocket")
        .body(full_body(Bytes::new()))
        .unwrap()
}
fn json_req(p: &str, body: Value) -> Request<ProxyBody> {
    let raw = body.to_string();
    Request::post(p)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, raw.len().to_string())
        .body(full_body(Bytes::from(raw)))
        .unwrap()
}

fn mp_req(p: &str, file: &[u8], model: Option<&str>) -> Request<ProxyBody> {
    let head = b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n";
    let mut b = [head.as_slice(), file, b"\r\n"].concat();
    if let Some(m) = model {
        let part = format!("--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{m}\r\n");
        b.extend_from_slice(part.as_bytes());
    }
    b.extend_from_slice(b"--b--\r\n");
    Request::post(p)
        .header(CONTENT_TYPE, "multipart/form-data; boundary=b")
        .header(CONTENT_LENGTH, b.len().to_string())
        .body(full_body(Bytes::from(b)))
        .unwrap()
}

async fn send(ctx: &ProxyContext, req: Request<ProxyBody>) -> (StatusCode, Value) {
    let r = handle_request(ctx.clone(), ([127, 0, 0, 1], 12345).into(), req).await;
    let st = r.status();
    let b = r.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn ok(ctx: &ProxyContext, req: Request<ProxyBody>) -> Value {
    let (st, v) = send(ctx, req).await;
    assert_eq!(st, StatusCode::OK);
    v
}

fn ids(list: &Value) -> Vec<&str> {
    list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["id"].as_str().unwrap())
        .collect()
}

fn body_model(echo: &Value) -> Value {
    serde_json::from_str::<Value>(echo["body"].as_str().unwrap()).unwrap()["model"].clone()
}

#[tokio::test]
async fn companion_cards() {
    let r0 = live_up("live-0", LIVE, "127.0.0.1:9");
    let r1 = live_up("live-1", LIVE, "127.0.0.1:10");
    let eff = effective_endpoints(vec![r0.clone(), r1.clone()], &[]);
    assert_eq!(
        eff.iter().filter(|e| e.upstream.model_name == TTS).count(),
        2
    );
    let ctx = route_ctx(vec![r0, r1], None, false);
    assert_eq!(
        ids(&ok(&ctx, get_req("/v1/models")).await),
        [LIVE, LLM, STT, TTS]
    );
    let llm = ok(&ctx, get_req(&format!("/v1/models/{LLM}"))).await;
    assert_eq!(llm["kindling_workload"], "llm");
    for k in "chat tools reasoning guided context_length max_model_len slots kv_cache_tokens default_sampling default_reasoning_effort default_thinking_budget vision vision_model audio audio_model object owned_by created".split(' ') {
        assert!(llm.get(k).is_some(), "missing {k}");
    }
    for k in "realtime conversation transcribe speech stream_asr_model stream_asr_sample_rate speech_model sample_rate codebooks vad".split(' ') {
        assert!(llm.get(k).is_none(), "unexpected {k}");
    }
    let stt = ok(&ctx, get_req(&format!("/v1/models/{STT}"))).await;
    assert_eq!(stt["kindling_workload"], "transcribe");
    assert!(stt["realtime"] == true && stt["transcribe"] == true && stt["vad"] == "silero_vad");
    assert!(stt["stream_asr_model"] == "nemotron_asr_stream" && stt["stream_asr_frame_ms"] == 80);
    assert!(stt.get("conversation").is_none() && stt.get("speech").is_none());
    let tts = ok(&ctx, get_req(&format!("/v1/models/{TTS}"))).await;
    assert!(tts["kindling_workload"] == "speech" && tts["speech"] == true);
    assert!(tts["speech_model"] == TTS && tts["sample_rate"] == 24000 && tts["codebooks"] == 8);
    assert!(tts.get("realtime").is_none() && tts.get("chat").is_none());
    let mut custom = live_up("c", "voice", "127.0.0.1:9");
    let mut edge = live_up("e", "-live", "127.0.0.1:9");
    let c_card = json!({"realtime": true, "stream_asr_model": "my-asr", "speech": true, "speech_model": "voice"});
    custom.model_card = Some(c_card);
    edge.model_card = Some(json!({"realtime": true, "stream_asr_model": ""}));
    let eps = effective_endpoints(vec![custom, edge], &[]);
    let got: Vec<_> = eps.into_iter().map(|e| e.upstream.model_name).collect();
    assert_eq!(got, ["voice", "-live", "voice-llm", "my-asr", "-live-llm"]);
}

#[tokio::test]
async fn companion_precedence() {
    let (la, ls) = spawn_echo("live").await;
    let (da, ds) = spawn_echo("dedicated").await;
    let (ra, rs) = spawn_echo("remote").await;
    let ded = |i, m, w, c| up(i, m, w, &da, Some(c));
    let eps = vec![
        live_up("live-0", LIVE, &la),
        ded("llm-0", LLM, "llm", json!({"owned_by": "ded-llm"})),
        ded(
            "tts-0",
            TTS,
            "speech",
            json!({"owned_by": "ded-tts", "speech": true}),
        ),
        ded(
            "asr-0",
            STT,
            "transcribe",
            json!({"owned_by": "ded-asr", "realtime": true}),
        ),
    ];
    let ctx = route_ctx(eps, None, true);
    for (id, owner) in [(LLM, "ded-llm"), (TTS, "ded-tts"), (STT, "ded-asr")] {
        assert_eq!(
            ok(&ctx, get_req(&format!("/v1/models/{id}"))).await["owned_by"],
            owner
        );
    }
    let e = ok(&ctx, post_m("/v1/chat/completions", LLM)).await;
    assert!(e["tag"] == "dedicated" && body_model(&e) == LLM);
    let routes = vec![
        rr(TTS, "speech", false, true, &ra, "m2"),
        rr(LIVE, "live", true, true, "127.0.0.1:9", "m2"),
    ];
    let spec = Some(RouterSpec {
        key: "rk".into(),
        routes,
    });
    let rctx = route_ctx(vec![live_up("live-1", LIVE, &la)], spec, true);
    assert_eq!(
        ids(&ok(&rctx, get_req("/v1/models")).await),
        [LIVE, LLM, STT, TTS]
    );
    assert_eq!(
        ok(&rctx, get_req(&format!("/v1/models/{TTS}"))).await["kindling_machine"],
        "m2"
    );
    let e = ok(&rctx, post_m("/v1/audio/speech", TTS)).await;
    assert!(e["tag"] == "remote" && e["fwd"] == "1");
    for h in [ls, ds, rs] {
        h.abort();
    }
}

#[tokio::test]
async fn companion_gating() {
    let (addr, srv) = spawn_echo("live").await;
    let (asr_addr, asr_srv) = spawn_echo("dedicated-asr").await;
    let live = live_up("live-0", LIVE, &addr);
    let ctx = route_ctx(vec![live.clone()], None, true);
    let mp = |m| mp_req("/v1/audio/transcriptions", b"WAV", m);
    for p in "/v1/chat/completions /v1/completions /v1/responses /v1/messages /tokenize".split(' ')
    {
        ok(&ctx, post_m(p, LLM)).await;
    }
    for req in [
        mp(Some(STT)),
        post_m("/v1/audio/speech", TTS),
        get_req(&format!("/v1/audio/voices?model={TTS}")),
        get_req(&format!("/v1/audio/voices/v1?model={TTS}")),
        ws_req(&format!("/v1/realtime?model={STT}&intent=transcription")),
        json_req("/v1/chat/completions", json!({"messages": []})),
        mp(None),
        json_req("/v1/audio/speech", json!({"input": "hi"})),
        get_req("/v1/audio/voices"),
        ws_req("/v1/realtime?intent=transcription"),
    ] {
        ok(&ctx, req).await;
    }
    for req in [
        mp(Some(LLM)),
        post_m("/v1/audio/speech", LLM),
        get_req(&format!("/v1/audio/voices?model={LLM}")),
        ws_req(&format!("/v1/realtime?model={LLM}&intent=transcription")),
        post_m("/v1/chat/completions", STT),
        post_m("/v1/audio/speech", STT),
        ws_req(&format!("/v1/realtime?model={STT}&intent=conversation")),
        ws_req(&format!("/v1/realtime?model={STT}&%69ntent=conversation")),
        post_m("/v1/chat/completions", TTS),
        mp(Some(TTS)),
        ws_req(&format!("/v1/realtime?model={TTS}&intent=transcription")),
    ] {
        assert_eq!(send(&ctx, req).await.0, StatusCode::NOT_FOUND);
    }
    for s in [
        "intent=transcription&%69ntent=conversation",
        &format!("%6dodel={LIVE}&intent=transcription"),
        "intent=bogus",
    ] {
        let u = format!("/v1/realtime?model={STT}&{s}");
        assert_eq!(send(&ctx, ws_req(&u)).await.0, StatusCode::BAD_REQUEST);
    }
    let mut no_rt = live.clone();
    no_rt.model_card.as_mut().unwrap()["realtime"] = json!(false);
    let ctx_nr = route_ctx(vec![no_rt], None, true);
    let card = ok(&ctx_nr, get_req(&format!("/v1/models/{STT}"))).await;
    assert!(card.get("realtime").is_none());
    let u = format!("/v1/realtime?model={STT}&intent=transcription");
    assert_eq!(
        send(&ctx_nr, ws_req(&u)).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    ok(&ctx_nr, mp(Some(STT))).await;
    let c = Some(json!({"realtime": true}));
    let ded = up("asr-0", "parakeet", "transcribe", &asr_addr, c);
    let dctx = route_ctx(vec![live, ded], None, true);
    let e = ok(&dctx, ws_req("/v1/realtime?intent=transcription")).await;
    assert_eq!(e["tag"], "dedicated-asr");
    srv.abort();
    asr_srv.abort();
}

#[tokio::test]
async fn companion_rewrites() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (addr, srv) = spawn_echo("live").await;
    let (fail_addr, fail_srv) = spawn_echo("503").await;
    let cl_eq = |e: &Value, n: usize| e["cl"].as_str().and_then(|s| s.parse().ok()) == Some(n);
    let ctx = route_ctx(vec![live_up("live-0", LIVE, &addr)], None, true);
    let echo = ok(&ctx, post_m("/v1/chat/completions", LLM)).await;
    assert!(body_model(&echo) == LIVE && cl_eq(&echo, echo["body"].as_str().unwrap().len()));

    // Multipart preserves binary audio with embedded LF boundary.
    let fake = b"\n--b\nContent-Disposition: form-data; name=\"model\"\n\nfake\n--b--\n";
    let audio = [
        &[0x00, 0xFF, 0xFE, 0x80][..],
        fake,
        &[0xDE, 0xAD, 0xBE, 0xEF],
    ]
    .concat();
    let echo = ok(&ctx, mp_req("/v1/audio/transcriptions", &audio, Some(STT))).await;
    let raw: Vec<u8> = echo["raw"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as u8)
        .collect();
    assert!(cl_eq(&echo, raw.len()));
    let strm = stream::once(async move { Ok::<_, std::io::Error>(Bytes::from(raw)) });
    let mut mp = multer::Multipart::new(strm, "b");
    let (mut got_file, mut got_model) = (Vec::new(), String::new());
    while let Some(f) = mp.next_field().await.unwrap() {
        match f.name() {
            Some("file") => got_file = f.bytes().await.unwrap().to_vec(),
            Some("model") => got_model = f.text().await.unwrap(),
            _ => {}
        }
    }
    assert_eq!((got_file, got_model), (audio, LIVE.into()));

    // Query `?model=` rewrites on voices and realtime.
    let del_u = format!("/v1/audio/voices/alice?model={TTS}&force=1");
    let del = Request::delete(del_u)
        .body(full_body(Bytes::new()))
        .unwrap();
    assert_eq!(
        ok(&ctx, del).await["uri"],
        format!("/v1/audio/voices/alice?model={LIVE}&force=1")
    );
    let want_rt = format!("/v1/realtime?model={LIVE}&intent=transcription");
    for q in [
        format!("model={STT}&intent=transcription"),
        format!("model={STT}"),
        format!("%6dodel={STT}&%69ntent=transcription"),
    ] {
        assert_eq!(
            ok(&ctx, ws_req(&format!("/v1/realtime?{q}"))).await["uri"],
            want_rt
        );
    }

    // Companion-aware engine preserves companion IDs. Query-selected POST replays on failover.
    let aware = |id: &str, a: &str| {
        let mut u = live_up(id, LIVE, a);
        u.model_card.as_mut().unwrap()["companion_models"] = json!([LLM, STT, TTS]);
        u
    };
    let ctx_a = route_ctx(vec![aware("live-a", &addr)], None, true);
    assert_eq!(
        body_model(&ok(&ctx_a, post_m("/v1/chat/completions", LLM)).await),
        LLM
    );
    let mpe = ok(
        &ctx_a,
        mp_req("/v1/audio/transcriptions", b"WAV", Some(STT)),
    )
    .await;
    assert!(mpe["body"].as_str().unwrap().contains(STT));
    let rte = ok(&ctx_a, ws_req(&format!("/v1/realtime?model={STT}"))).await;
    assert_eq!(
        rte["uri"],
        format!("/v1/realtime?model={STT}&intent=transcription")
    );
    ok(
        &ctx_a,
        json_req("/v1/chat/completions", json!({"messages": []})),
    )
    .await;
    let failover = |u0: Upstream, u1: Upstream| {
        u1.in_flight.store(1, SeqCst);
        route_ctx(vec![u0, u1], None, true)
    };
    let ctx_f = failover(
        live_up("live-0", LIVE, &fail_addr),
        live_up("live-1", LIVE, &addr),
    );
    let u = format!("/v1/chat/completions?model={LLM}");
    let e = ok(&ctx_f, post_m(&u, LLM)).await;
    assert!(body_model(&e) == LIVE && e["uri"] == format!("/v1/chat/completions?model={LIVE}"));
    let u = format!("/v1/audio/transcriptions?model={STT}");
    let e = ok(&ctx_f, mp_req(&u, b"WAV", Some(STT))).await;
    assert!(e["uri"] == format!("/v1/audio/transcriptions?model={LIVE}"));
    assert!(e["body"].as_str().unwrap().contains(LIVE));
    let ctx_af = failover(aware("live-a0", &fail_addr), aware("live-a1", &addr));
    let u = format!("/v1/chat/completions?model={LLM}");
    let e = ok(&ctx_af, post_m(&u, LLM)).await;
    assert!(body_model(&e) == LLM && e["uri"] == u);

    // RFC 6455 WebSocket upgrade rewrites URI and bridges frames.
    let (px_l, px_ctx) = (TcpListener::bind("127.0.0.1:0").await.unwrap(), ctx.clone());
    let px_addr = px_l.local_addr().unwrap();
    let px_srv = tokio::spawn(async move {
        let (s, peer) = px_l.accept().await.unwrap();
        let svc = service_fn(move |req: Request<Incoming>| {
            let c = px_ctx.clone();
            async move { Ok::<_, Infallible>(handle_request(c, peer, req.map(BodyExt::boxed)).await) }
        });
        let b = auto::Builder::new(TokioExecutor::new());
        let _ = b.serve_connection_with_upgrades(TokioIo::new(s), svc).await;
    });
    let tcp = TokioIo::new(TcpStream::connect(px_addr).await.unwrap());
    let (mut tx, conn) = hyper::client::conn::http1::handshake(tcp).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });
    let mut up = ws_req(&format!("/v1/realtime?model={STT}"));
    for (k, v) in [
        ("connection", "Upgrade"),
        ("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ("sec-websocket-version", "13"),
    ] {
        up.headers_mut()
            .insert(HeaderName::from_static(k), HeaderValue::from_static(v));
    }
    let mut resp = tx.send_request(up).await.unwrap();
    let acc = resp
        .headers()
        .get(SEC_WEBSOCKET_ACCEPT)
        .and_then(|v| v.to_str().ok());
    assert!(
        resp.status() == StatusCode::SWITCHING_PROTOCOLS
            && acc == Some("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
    );
    let mut io = TokioIo::new(hyper::upgrade::on(&mut resp).await.unwrap());
    let m = [0x37u8, 0xfa, 0x21, 0x3d];
    let masked = b"ping".iter().enumerate().map(|(i, b)| b ^ m[i % 4]);
    let frame: Vec<u8> = [0x81, 0x84, m[0], m[1], m[2], m[3]]
        .into_iter()
        .chain(masked)
        .collect();
    io.write_all(&frame).await.unwrap();
    let mut got = Vec::new();
    io.read_to_end(&mut got).await.unwrap();
    let want_ws = format!("{want_rt}ping");
    assert!(got.len() >= 2 && got[0] == 0x81 && got[1] as usize == got.len() - 2);
    assert_eq!(&got[2..], want_ws.as_bytes());
    for h in [srv, fail_srv, px_srv] {
        h.abort();
    }
}
