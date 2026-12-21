use super::*;

pub(super) fn local_target(ep: &LocalEndpoint) -> Target {
    Target {
        authority: ep.upstream.authority.clone(),
        bearer: ep.upstream.bearer.clone(),
        instance_id: Some(ep.upstream.instance_id.clone()),
        in_flight: Some(Arc::clone(&ep.upstream.in_flight)),
        meter: ep.upstream.meter,
        rewrite_model: ep.rewrite_model.clone(),
    }
}

pub(super) fn card_flag(ep: &Upstream, key: &str) -> bool {
    ep.model_card
        .as_ref()
        .and_then(|c| c.get(key))
        .and_then(Value::as_bool)
        == Some(true)
}

/// Voice uploads and deletions. Reads never match.
pub(super) fn is_voice_write(method: &Method, path: &str) -> bool {
    (path == "/v1/audio/voices" || path.starts_with("/v1/audio/voices/"))
        && !matches!(*method, Method::GET | Method::HEAD)
}

/// Effective capabilities derived from workload and model card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub llm: bool,
    pub transcribe: bool,
    pub speech: bool,
    pub diarize: bool,
    pub realtime: bool,
    pub conversation: bool,
}

impl ModelCapabilities {
    pub fn from_upstream(ep: &Upstream) -> Self {
        let flag = |key: &str| {
            ep.model_card
                .as_ref()
                .and_then(|c| c.get(key))
                .and_then(Value::as_bool)
        };
        let is_live = ep.workload == kindling_core::recipe::LIVE_WORKLOAD;
        let realtime = flag("realtime") == Some(true);
        let conversation = flag("conversation").unwrap_or(is_live && realtime);
        let multi = is_live || conversation;
        let llm = multi || ep.workload == "llm";
        let transcribe = multi || ep.workload == "transcribe" || flag("transcribe") == Some(true);
        // Speech and diarization flags from model card.
        let speech = ep.workload == "speech" || flag("speech") == Some(true);
        // Streaming diarizing transcribers also answer `/v1/diarize`.
        let diarize = ep.workload == "diarize"
            || (ep.workload == "transcribe" && realtime && flag("diarize") == Some(true));
        Self {
            llm,
            transcribe,
            speech,
            diarize,
            realtime,
            conversation,
        }
    }

    pub fn from_route(route: &RouterRoute) -> Self {
        let is_live = route.workload == kindling_core::recipe::LIVE_WORKLOAD;
        let realtime = route.realtime;
        let conversation = is_live && realtime;
        let llm = is_live || route.workload == "llm";
        let transcribe = is_live || route.workload == "transcribe";
        // Advertised speech and primary remote workload.
        let speech = route.speech || route.workload == "speech";
        let diarize = route.workload == "diarize";
        Self {
            llm,
            transcribe,
            speech,
            diarize,
            realtime,
            conversation,
        }
    }

    pub fn serves_workload(&self, primary_workload: &str, workload: &str) -> bool {
        if primary_workload == workload {
            return true;
        }
        if matches!(workload, "llm" | "transcribe") {
            return if workload == "llm" {
                self.llm
            } else {
                self.transcribe
            };
        }
        (workload == "speech" && self.speech) || (workload == "diarize" && self.diarize)
    }

    /// Adds secondary capability flags without overwriting engine flags.
    pub fn annotate_card(&self, primary_workload: &str, card: &mut serde_json::Map<String, Value>) {
        if self.transcribe && primary_workload != "transcribe" {
            card.entry("transcribe".to_string())
                .or_insert(Value::Bool(true));
        }
        if self.speech && primary_workload != "speech" {
            card.entry("speech".to_string())
                .or_insert(Value::Bool(true));
        }
    }
}

/// Checks local route capabilities, including streaming diarization.
pub(super) fn serves_route(ep: &Upstream, workload: &str, route_pattern: &str) -> bool {
    let caps = ModelCapabilities::from_upstream(ep);
    caps.serves_workload(&ep.workload, workload) || (route_pattern == "/v1/diarize" && caps.diarize)
}

/// Capabilities-driven remote route check.
pub(super) fn remote_serves_workload(route: &RouterRoute, workload: &str) -> bool {
    ModelCapabilities::from_route(route).serves_workload(&route.workload, workload)
}

/// Whether the card's `routes` cover `path`, never reserved control paths.
pub(super) fn advertised_route(ep: &Upstream, path: &str) -> Option<String> {
    let routes = ep.model_card.as_ref()?.get("routes")?.as_array()?;
    for entry in routes {
        let Some(raw) = entry.as_str() else {
            continue;
        };
        let route = raw.trim_end_matches('/');
        if !is_safe_advertised_route(route) {
            continue;
        }
        // Exact path or a `/` sub-path.
        if path == route
            || path
                .strip_prefix(route)
                .is_some_and(|rest| rest.starts_with('/'))
        {
            return Some(route.to_string());
        }
    }
    None
}

fn is_safe_advertised_route(route: &str) -> bool {
    if !route.starts_with('/')
        || route.len() < 2
        || route.len() > 128
        || route.contains("..")
        || route.bytes().any(|b| !b.is_ascii_graphic())
    {
        return false;
    }
    !matches!(
        route,
        "/health" | "/metrics" | "/v1/models" | "/v1/realtime"
    ) && !route.starts_with("/v1/models/")
}

/// Healthy replica for `model` or the sole one, sticky-aware.
pub(super) fn resolve_local<'a>(
    candidates: &'a [LocalEndpoint],
    model: Option<&str>,
    health: &UpstreamHealth,
    affinity_key: Option<&str>,
    now: Instant,
) -> Option<&'a LocalEndpoint> {
    match model {
        Some(m) => pick_upstream_with_health(candidates, m, health, &[], affinity_key, now),
        // No model: only if primary upstreams share one name.
        None => {
            let mut primaries = candidates.iter().filter(|c| !c.is_companion());
            let first = primaries.next()?;
            if primaries.all(|c| c.upstream.model_name == first.upstream.model_name) {
                pick_upstream_with_health(
                    candidates,
                    &first.upstream.model_name,
                    health,
                    &[],
                    affinity_key,
                    now,
                )
            } else {
                None
            }
        }
    }
}

/// Rendezvous hash, so separate gateway pods rank replicas identically.
fn rendezvous_score(affinity_key: &str, instance_id: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(affinity_key.as_bytes());
    hasher.update([0u8]);
    hasher.update(instance_id.as_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Rendezvous or least-loaded healthy replica, else the soonest to recover.
pub(super) fn pick_upstream_with_health<'a>(
    candidates: &'a [LocalEndpoint],
    model: &str,
    health: &UpstreamHealth,
    excluded: &[String],
    affinity_key: Option<&str>,
    now: Instant,
) -> Option<&'a LocalEndpoint> {
    let eligible: Vec<&LocalEndpoint> = candidates
        .iter()
        .filter(|u| {
            u.upstream.model_name == model && !excluded.iter().any(|e| e == &u.upstream.instance_id)
        })
        .collect();
    if eligible.is_empty() {
        return None;
    }

    let mut healthy: Vec<&LocalEndpoint> = eligible
        .iter()
        .copied()
        .filter(|u| health.is_healthy(&u.upstream.instance_id, now))
        .collect();
    if !healthy.is_empty() {
        // Sticky: rendezvous with bounded load, else least in-flight.
        if healthy.len() > 1
            && healthy.iter().any(|u| u.upstream.sticky)
            && let Some(key) = affinity_key
        {
            let min_in_flight = healthy
                .iter()
                .map(|u| u.upstream.in_flight.load(Ordering::SeqCst))
                .min()?;
            let max_allowed = min_in_flight.saturating_add(STICKY_OVERLOAD_SKEW);
            healthy.sort_by(|a, b| {
                rendezvous_score(key, &b.upstream.instance_id)
                    .cmp(&rendezvous_score(key, &a.upstream.instance_id))
                    .then_with(|| a.upstream.instance_id.cmp(&b.upstream.instance_id))
            });
            if let Some(chosen) = healthy
                .iter()
                .copied()
                .find(|u| u.upstream.in_flight.load(Ordering::SeqCst) <= max_allowed)
            {
                return Some(chosen);
            }
            return healthy.first().copied();
        }
        return pick_least_in_flight(&healthy);
    }

    // All cooling down: fail open to the soonest to recover.
    let earliest = eligible
        .iter()
        .filter_map(|u| health.cooldown_until(&u.upstream.instance_id))
        .min();
    let soonest: Vec<&LocalEndpoint> = match earliest {
        Some(ts) => eligible
            .iter()
            .copied()
            .filter(|u| health.cooldown_until(&u.upstream.instance_id) == Some(ts))
            .collect(),
        None => eligible,
    };
    pick_least_in_flight(&soonest)
}

/// Affinity key: session headers, JSON fields, prompt prefix, then user.
pub(super) fn extract_affinity_key(
    route_pattern: &str,
    headers: &HeaderMap,
    json_body: Option<&Value>,
) -> Option<String> {
    // 1. Session headers.
    for hdr in [
        "x-session-id",
        "x-litellm-session-id",
        "x-prompt-cache-key",
        "x-affinity",
    ] {
        if let Some(val) = headers
            .get(hdr)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("hdr:{val}"));
        }
    }

    // 2. Explicit JSON fields.
    let body = json_body?;
    for key in ["prompt_cache_key", "session_id"] {
        if let Some(val) = body
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("key:{val}"));
        }
    }
    if let Some(val) = body
        .get("metadata")
        .and_then(|m| m.get("session_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("key:{val}"));
    }

    // 3. Prompt prefix, on generation routes.
    if let Some(prefix) = extract_prompt_prefix_fingerprint(route_pattern, body) {
        return Some(prefix);
    }

    // 4. User identifier.
    if let Some(val) = body
        .get("user")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("user:{val}"));
    }
    if let Some(val) = body
        .get("metadata")
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("user:{val}"));
    }

    None
}

fn push_capped(buf: &mut String, piece: &str) {
    if buf.len() >= AFFINITY_PREFIX_MAX_BYTES || piece.is_empty() {
        return;
    }
    let remaining = AFFINITY_PREFIX_MAX_BYTES - buf.len();
    if piece.len() <= remaining {
        buf.push_str(piece);
    } else {
        let mut end = remaining;
        while end > 0 && !piece.is_char_boundary(end) {
            end -= 1;
        }
        buf.push_str(&piece[..end]);
    }
}

fn push_value_capped(buf: &mut String, val: &Value) {
    if buf.len() >= AFFINITY_PREFIX_MAX_BYTES {
        return;
    }
    if let Some(s) = val.as_str() {
        push_capped(buf, s);
    } else if let Ok(s) = serde_json::to_string(val) {
        push_capped(buf, &s);
    }
}

/// Hashes system context and first turn, stable across follow-ups.
fn extract_prompt_prefix_fingerprint(route_pattern: &str, body: &Value) -> Option<String> {
    let mut prefix = String::new();
    match route_pattern {
        "/v1/chat/completions" => {
            let msgs = body.get("messages").and_then(Value::as_array)?;
            for msg in msgs {
                let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
                push_capped(&mut prefix, role);
                push_capped(&mut prefix, ":");
                if let Some(content) = msg.get("content") {
                    push_value_capped(&mut prefix, content);
                }
                push_capped(&mut prefix, "\n");
                // Include leading system/developer prompts plus the first non-system turn.
                if !matches!(role, "system" | "developer") {
                    break;
                }
            }
        }
        "/v1/messages" => {
            if let Some(sys) = body.get("system") {
                push_capped(&mut prefix, "system:");
                push_value_capped(&mut prefix, sys);
                push_capped(&mut prefix, "\n");
            }
            if let Some(first) = body
                .get("messages")
                .and_then(Value::as_array)
                .and_then(|m| m.first())
            {
                push_value_capped(&mut prefix, first);
            }
        }
        "/v1/responses" => {
            if let Some(inst) = body.get("instructions") {
                push_capped(&mut prefix, "instructions:");
                push_value_capped(&mut prefix, inst);
                push_capped(&mut prefix, "\n");
            }
            if let Some(input) = body.get("input") {
                match input {
                    Value::Array(items) => {
                        if let Some(first) = items.first() {
                            push_value_capped(&mut prefix, first);
                        }
                    }
                    other => push_value_capped(&mut prefix, other),
                }
            }
        }
        "/v1/completions" => {
            if let Some(prompt) = body.get("prompt") {
                match prompt {
                    Value::Array(items) => {
                        if let Some(first) = items.first() {
                            push_value_capped(&mut prefix, first);
                        }
                    }
                    other => push_value_capped(&mut prefix, other),
                }
            }
        }
        _ => return None,
    }

    if prefix.trim().is_empty() {
        None
    } else {
        Some(format!("prefix:{route_pattern}:{prefix}"))
    }
}

fn pick_least_in_flight<'a>(pool: &[&'a LocalEndpoint]) -> Option<&'a LocalEndpoint> {
    let least = pool
        .iter()
        .map(|u| u.upstream.in_flight.load(Ordering::SeqCst))
        .min()?;
    let tied: Vec<&LocalEndpoint> = pool
        .iter()
        .copied()
        .filter(|u| u.upstream.in_flight.load(Ordering::SeqCst) == least)
        .collect();
    tied.choose(&mut rand::rng()).copied()
}

pub(super) async fn handle_realtime_request(
    ctx: ProxyContext,
    key_id: Option<String>,
    mut req: Request<ProxyBody>,
) -> Response<ProxyBody> {
    let is_ws_upgrade = req
        .headers()
        .get(UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    if !is_ws_upgrade {
        return json_response(
            StatusCode::UPGRADE_REQUIRED,
            &json!({"error": "websocket upgrade required"}),
        );
    }

    // 1. If Origin is present, it must match the portal.
    if let Some(origin_val) = req.headers().get(ORIGIN) {
        let allowed = portal_origin();
        if origin_val.to_str().ok() != Some(allowed.as_str()) {
            return json_response(StatusCode::FORBIDDEN, &json!({"error": "forbidden origin"}));
        }
    }

    // 2. Pick a local endpoint. Conversations never get transcript-only models.
    let query = req.uri().query().unwrap_or("");
    let models = query_params(query, "model");
    let intents = query_params(query, "intent");
    if models.len() > 1 || intents.len() > 1 {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": "duplicate model or intent query parameter"}),
        );
    }
    let model = models.into_iter().next().filter(|s| !s.is_empty());
    let intent = intents.into_iter().next();
    if let Some(ref val) = intent
        && !matches!(val.as_str(), "transcription" | "conversation")
    {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": "unsupported realtime intent"}),
        );
    }
    let conversation = intent.as_deref() == Some("conversation");
    let router = if req.headers().contains_key(HEADER_FORWARDED) {
        None
    } else {
        ctx.route.router().await
    };
    let remote = router.as_ref().map(|r| r.routes.as_slice()).unwrap_or(&[]);
    let candidates: Vec<LocalEndpoint> = effective_endpoints(ctx.route.endpoints().await, remote)
        .into_iter()
        .filter(|ep| {
            let caps = ModelCapabilities::from_upstream(&ep.upstream);
            caps.realtime && (!conversation || caps.conversation)
        })
        .collect();

    if candidates.is_empty() {
        let error = if conversation {
            "no running conversation instance"
        } else {
            "no running realtime instance"
        };
        return json_response(StatusCode::SERVICE_UNAVAILABLE, &json!({ "error": error }));
    }

    // Without a model, prefer dedicated transcript-only models.
    let transcript_only: Vec<LocalEndpoint> = candidates
        .iter()
        .filter(|ep| {
            !ep.is_companion() && !ModelCapabilities::from_upstream(&ep.upstream).conversation
        })
        .cloned()
        .collect();
    let pool = if model.is_none()
        && intent.as_deref() == Some("transcription")
        && !transcript_only.is_empty()
    {
        &transcript_only
    } else {
        &candidates
    };
    let affinity_key = extract_affinity_key("/v1/realtime", req.headers(), None);
    let Some(chosen_ep) = resolve_local(
        pool,
        model.as_deref(),
        &ctx.health,
        affinity_key.as_deref(),
        Instant::now(),
    )
    .cloned() else {
        return model_not_found_response(pool, &[]);
    };
    let force_transcription = chosen_ep.is_companion()
        && !ModelCapabilities::from_upstream(&chosen_ep.upstream).conversation;
    let rewrite_model = chosen_ep.rewrite_model;
    let chosen = chosen_ep.upstream;

    // 3. Build upstream WebSocket upgrade request.
    let raw_pq = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/v1/realtime");
    let path_and_query =
        rewrite_realtime_query(raw_pq, rewrite_model.as_deref(), force_transcription);
    // The engine routes origin-form targets on this direct connection.
    let rewritten_protocols = rewrite_ws_protocols(req.headers());
    let mut up_builder = Request::builder().method(Method::GET).uri(&path_and_query);
    if let Some(headers) = up_builder.headers_mut() {
        for (name, val) in req.headers() {
            let lower = name.as_str();
            if lower.eq_ignore_ascii_case("authorization")
                || lower.eq_ignore_ascii_case("x-api-key")
                || lower.eq_ignore_ascii_case("host")
                || lower.eq_ignore_ascii_case("sec-websocket-protocol")
            {
                continue;
            }
            headers.append(name.clone(), val.clone());
        }
        if let Some(proto_val) = rewritten_protocols
            && let Ok(hv) = HeaderValue::from_str(&proto_val)
        {
            headers.insert(SEC_WEBSOCKET_PROTOCOL, hv);
        }
        if let Ok(host_val) = HeaderValue::from_str(&chosen.authority) {
            headers.insert(HOST, host_val);
        }
        if let Ok(auth_val) = HeaderValue::from_str(&format!("Bearer {}", chosen.bearer)) {
            headers.insert(AUTHORIZATION, auth_val);
        }
    }

    let Ok(upstream_req) = up_builder.body(full_body(Bytes::new())) else {
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({"error": "failed to build upstream request"}),
        );
    };

    let client_upgrade = hyper::upgrade::on(&mut req);
    let start_instant = Instant::now();
    let req_start_epoch_ms = now_epoch_ms();
    if let Some(ref on_busy) = ctx.on_busy {
        on_busy();
    }
    let in_flight_guard = ctx
        .idle
        .begin()
        .count_upstream(Some(Arc::clone(&chosen.in_flight)));

    let connect_fut = TcpStream::connect(chosen.authority.as_str());
    let connect_res = if !ctx.retry_policy.connect_timeout.is_zero() {
        match tokio::time::timeout(ctx.retry_policy.connect_timeout, connect_fut).await {
            Ok(res) => res.ok(),
            Err(_) => None,
        }
    } else {
        connect_fut.await.ok()
    };
    let Some(stream) = connect_res else {
        return realtime_failure(
            &ctx,
            &chosen,
            in_flight_guard,
            start_instant,
            key_id.as_deref(),
            "upstream unavailable",
        )
        .await;
    };

    let (mut sender, conn) = match hyper::client::conn::http1::handshake(TokioIo::new(stream)).await
    {
        Ok(pair) => pair,
        Err(_) => {
            return realtime_failure(
                &ctx,
                &chosen,
                in_flight_guard,
                start_instant,
                key_id.as_deref(),
                "upstream handshake failed",
            )
            .await;
        }
    };

    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });

    let mut upstream_resp = match sender.send_request(upstream_req).await {
        Ok(resp) => resp,
        Err(_) => {
            return realtime_failure(
                &ctx,
                &chosen,
                in_flight_guard,
                start_instant,
                key_id.as_deref(),
                "upstream unavailable",
            )
            .await;
        }
    };

    // 4. Non-101 relayed as normal response.
    let status = upstream_resp.status();
    if is_retryable_status(status) {
        ctx.health
            .record_failure(&chosen.instance_id, &ctx.retry_policy, Instant::now());
    } else {
        ctx.health.record_success(&chosen.instance_id);
    }
    if status != StatusCode::SWITCHING_PROTOCOLS {
        let (resp_parts, resp_body) = upstream_resp.into_parts();
        let tracked = MetricsTrackingBody {
            inner: resp_body,
            metrics: Arc::clone(&ctx.metrics),
            meter: chosen.meter,
            instance_id: chosen.instance_id,
            route: "/v1/realtime".to_string(),
            key_id,
            status: status.as_u16(),
            started_at: start_instant,
            req_start_epoch_ms,
            track_streaming_metrics: false,
            first_byte_ms: None,
            sse_pending: Vec::new(),
            busy_started: false,
            finished: false,
            _in_flight: Some(in_flight_guard),
        };
        return relay_response(status, &resp_parts.headers, tracked.boxed());
    }

    // 5. Bridge the upgrade both ways, record metrics on close.
    let mut out = Response::builder().status(StatusCode::SWITCHING_PROTOCOLS);
    if let Some(headers) = out.headers_mut() {
        for hdr_name in [
            UPGRADE,
            CONNECTION,
            SEC_WEBSOCKET_ACCEPT,
            SEC_WEBSOCKET_PROTOCOL,
        ] {
            if let Some(val) = upstream_resp.headers().get(&hdr_name) {
                headers.insert(hdr_name, val.clone());
            }
        }
    }

    let upstream_upgrade = hyper::upgrade::on(&mut upstream_resp);
    let metrics = Arc::clone(&ctx.metrics);
    let instance_id = chosen.instance_id;
    let meter = chosen.meter;
    tokio::spawn(async move {
        let _guard = in_flight_guard;
        if let (Ok(client_upgraded), Ok(upstream_upgraded)) =
            tokio::join!(client_upgrade, upstream_upgrade)
        {
            let mut client_io = TokioIo::new(client_upgraded);
            let mut upstream_io = TokioIo::new(upstream_upgraded);
            let _ = tokio::io::copy_bidirectional(&mut client_io, &mut upstream_io).await;
        }
        let duration_ms = start_instant.elapsed().as_millis() as u64;
        if meter {
            metrics
                .end_request(
                    &instance_id,
                    "/v1/realtime",
                    101,
                    duration_ms,
                    None,
                    key_id.as_deref(),
                    now_epoch_ms(),
                )
                .await;
        }
    });

    out.body(full_body(Bytes::new())).unwrap_or_else(|_| {
        json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({"error": "upgrade response error"}),
        )
    })
}

fn rewrite_ws_protocols(headers: &HeaderMap) -> Option<String> {
    let mut kept: Vec<&str> = Vec::new();
    for val in headers.get_all(SEC_WEBSOCKET_PROTOCOL) {
        if let Ok(raw) = val.to_str() {
            for entry in raw.split(',') {
                let trimmed = entry.trim();
                if !trimmed.is_empty() && !trimmed.starts_with(WS_API_KEY_PREFIX) {
                    kept.push(trimmed);
                }
            }
        }
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(", "))
    }
}

async fn realtime_failure(
    ctx: &ProxyContext,
    chosen: &Upstream,
    in_flight_guard: InFlightGuard,
    start_instant: Instant,
    key_id: Option<&str>,
    message: &str,
) -> Response<ProxyBody> {
    ctx.health
        .record_failure(&chosen.instance_id, &ctx.retry_policy, Instant::now());
    drop(in_flight_guard);
    let elapsed = start_instant.elapsed().as_millis() as u64;
    if chosen.meter {
        ctx.metrics
            .end_request(
                &chosen.instance_id,
                "/v1/realtime",
                502,
                elapsed,
                None,
                key_id,
                now_epoch_ms(),
            )
            .await;
    }
    json_response(StatusCode::BAD_GATEWAY, &json!({"error": message}))
}
