use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream;
use http::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
    ACCESS_CONTROL_MAX_AGE, AUTHORIZATION, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST,
    HeaderMap, HeaderName, HeaderValue, ORIGIN, SEC_WEBSOCKET_ACCEPT, SEC_WEBSOCKET_PROTOCOL,
    UPGRADE, VARY,
};
use http::{Method, Request, Response, StatusCode, Uri};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Body, Frame, Incoming};
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
use kindling_core::idle::{IdleTracker, InFlightGuard};
use kindling_core::metrics::{MetricsStore, now_epoch_ms};
use kindling_core::net::is_loopback_bind;
use kindling_core::proto::{
    DecodedApiKey, DesiredSettings, HealthInstance, HealthResponse, LocalStatus, RouterRoute,
    RouterSpec,
};
use kindling_core::surface::{EngineSurface, WorkloadRoutes};
use rand::seq::IndexedRandom;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
mod companion;
use companion::*;
mod routing;
pub use routing::ModelCapabilities;
use routing::*;
mod forwarding;
use forwarding::*;

const MAX_JSON_BODY_BYTES: usize = 64 * 1024 * 1024;
// The operator gateway shares this default.
pub const DEFAULT_MAX_MULTIPART_BODY_BYTES: usize = 100 * 1024 * 1024;
const REMOTE_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Max in-flight skew before a sticky session spills over.
const STICKY_OVERLOAD_SKEW: usize = 4;
/// Max prefix bytes hashed for an automatic affinity key.
const AFFINITY_PREFIX_MAX_BYTES: usize = 4096;
const DEFAULT_MAX_RETRIES: usize = 2;
const DEFAULT_UNHEALTHY_THRESHOLD: u32 = 3;
const DEFAULT_COOLDOWN_SECS: u64 = 30;
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 5;
const HEADER_FORWARDED: &str = "x-kindling-forwarded";
const WS_API_KEY_PREFIX: &str = "openai-insecure-api-key.";

/// Upstream retry, failover, and passive replica health policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Max failovers onto other replicas. `0` disables retries.
    pub max_retries: usize,
    /// Also retry upstream `502`/`503`/`504`, not just transport errors.
    pub retry_5xx: bool,
    /// Consecutive retryable failures before cooldown (`0`: never).
    pub unhealthy_threshold: u32,
    /// How long a cooled-down replica is skipped.
    pub cooldown: Duration,
    /// TCP connect timeout for upstream requests (`Duration::ZERO` disables it).
    pub connect_timeout: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            retry_5xx: true,
            unhealthy_threshold: DEFAULT_UNHEALTHY_THRESHOLD,
            cooldown: Duration::from_secs(DEFAULT_COOLDOWN_SECS),
            connect_timeout: Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct ReplicaHealthEntry {
    consecutive_failures: u32,
    cooldown_until: Option<Instant>,
}

/// Passive per-replica health and cooldown tracker shared across proxy requests.
#[derive(Debug, Default)]
pub struct UpstreamHealth {
    entries: Mutex<HashMap<String, ReplicaHealthEntry>>,
}

impl UpstreamHealth {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Returns true when the replica is not currently in cooldown.
    pub fn is_healthy(&self, instance_id: &str, now: Instant) -> bool {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(instance_id)
            .and_then(|e| e.cooldown_until)
            .is_none_or(|until| now >= until)
    }

    fn cooldown_until(&self, instance_id: &str) -> Option<Instant> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(instance_id).and_then(|e| e.cooldown_until)
    }

    /// Clears consecutive failure count and any active cooldown for `instance_id`.
    pub fn record_success(&self, instance_id: &str) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(instance_id);
    }

    /// Records a retryable failure. Enters cooldown once `policy.unhealthy_threshold` is reached.
    pub fn record_failure(&self, instance_id: &str, policy: &RetryPolicy, now: Instant) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(instance_id.to_string()).or_default();
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if policy.unhealthy_threshold > 0
            && !policy.cooldown.is_zero()
            && entry.consecutive_failures >= policy.unhealthy_threshold
        {
            entry.cooldown_until = Some(now + policy.cooldown);
        }
    }

    /// Drops health entries for replicas gone from the routes.
    pub fn prune(&self, live: &[Upstream]) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() {
            return;
        }
        guard.retain(|id, _| live.iter().any(|u| u.instance_id == *id));
    }
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
    )
}

fn build_http_client(connect_timeout: Option<Duration>) -> Client<HttpConnector, ProxyBody> {
    let mut connector = HttpConnector::new();
    connector.enforce_http(true);
    if let Some(t) = connect_timeout.filter(|d| !d.is_zero()) {
        connector.set_connect_timeout(Some(t));
    }
    Client::builder(TokioExecutor::new()).build(connector)
}

pub type ProxyBody = BoxBody<Bytes, hyper::Error>;

/// Allowed portal origin. Debug builds honor `KINDLING_PORTAL_URL`.
pub fn portal_origin() -> String {
    let url = kindling_core::portal_url();
    if let Ok(uri) = url.parse::<Uri>()
        && let (Some(scheme), Some(authority)) = (uri.scheme_str(), uri.authority())
    {
        return format!("{scheme}://{authority}");
    }
    kindling_core::DEFAULT_PORTAL_URL.to_string()
}

/// Client API key from bearer auth, `x-api-key` or WebSocket protocol.
fn extract_api_key(headers: &HeaderMap) -> Option<&str> {
    // `Authorization: Bearer`, scheme case-insensitive.
    if let Some(auth) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok())
        && let Some((scheme, rest)) = auth.trim().split_once(char::is_whitespace)
        && scheme.eq_ignore_ascii_case("bearer")
    {
        let token = rest.trim();
        if !token.is_empty() {
            return Some(token);
        }
    }
    if let Some(raw) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let token = raw.trim();
        if !token.is_empty() {
            return Some(token);
        }
    }
    // `openai-insecure-api-key.<token>` subprotocol entry.
    for val in headers.get_all(SEC_WEBSOCKET_PROTOCOL) {
        if let Ok(raw) = val.to_str() {
            for entry in raw.split(',') {
                if let Some(token) = entry.trim().strip_prefix(WS_API_KEY_PREFIX)
                    && !token.is_empty()
                {
                    return Some(token);
                }
            }
        }
    }
    None
}

/// Constant-time check of all keys, returning the matching `key_id`.
pub fn authenticate_key(headers: &HeaderMap, keys: &[DecodedApiKey]) -> Option<String> {
    let token = extract_api_key(headers)?;
    let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    let mut matched: Option<&str> = None;
    // No early exit: timing must not leak matches.
    for key in keys {
        if bool::from(digest.ct_eq(&key.sha256)) {
            matched = Some(key.id.as_str());
        }
    }
    matched.map(str::to_string)
}

/// One backend replica the proxy may forward to.
#[derive(Clone)]
pub struct Upstream {
    pub instance_id: String,
    pub model_name: String,
    pub workload: String,
    /// `host:port` the proxy connects to.
    pub authority: String,
    pub bearer: String,
    pub model_card: Option<Value>,
    /// Requests now forwarded here, shared across clones and calls.
    pub in_flight: Arc<AtomicUsize>,
    /// Record requests to this upstream in the `MetricsStore`.
    pub meter: bool,
    /// Cache-aware sticky routing across replicas of this model.
    pub sticky: bool,
}

/// The backends the proxy fronts: daemon supervisor or gateway pods.
pub trait RouteTable: Send + Sync {
    fn settings(&self) -> BoxFuture<'_, DesiredSettings>;
    fn subscribe_settings(&self) -> watch::Receiver<DesiredSettings>;
    fn decoded_api_keys(&self) -> BoxFuture<'_, Vec<DecodedApiKey>>;
    /// Running upstreams only.
    fn endpoints(&self) -> BoxFuture<'_, Vec<Upstream>>;
    fn router(&self) -> BoxFuture<'_, Option<RouterSpec>>;
    fn health_instances(&self) -> BoxFuture<'_, Vec<HealthInstance>>;
    fn set_proxy_error(&self, err: Option<String>) -> BoxFuture<'_, ()>;
}

/// `/kindling/status` data and listener-bind hook, provided by local daemons.
pub trait StatusProvider: Send + Sync + 'static {
    fn local_status(&self) -> BoxFuture<'_, LocalStatus>;
    fn on_bound(&self, _addr: SocketAddr) {}
    fn as_any(&self) -> &dyn std::any::Any;
}

#[derive(Clone)]
pub struct ProxyContext {
    pub route: Arc<dyn RouteTable>,
    pub status: Option<Arc<dyn StatusProvider>>,
    pub metrics: Arc<MetricsStore>,
    pub idle: Arc<IdleTracker>,
    pub on_busy: Option<Arc<dyn Fn() + Send + Sync>>,
    pub client: Client<HttpConnector, ProxyBody>,
    pub remote_client: Client<HttpConnector, ProxyBody>,
    pub retry_policy: RetryPolicy,
    pub health: Arc<UpstreamHealth>,
    pub max_multipart_body_bytes: usize,
    /// Fixed route table for tests. `None`: the engine's routes.
    pub workload_routes: Option<Arc<WorkloadRoutes>>,
}

impl ProxyContext {
    /// Proxy over any [`RouteTable`], 404 on `/kindling/status` without `status`.
    pub fn with_route_table(
        route: Arc<dyn RouteTable>,
        status: Option<Arc<dyn StatusProvider>>,
        metrics: Arc<MetricsStore>,
        idle: Arc<IdleTracker>,
    ) -> Self {
        let retry_policy = RetryPolicy::default();
        let client = build_http_client(Some(retry_policy.connect_timeout));
        let remote_client = build_http_client(Some(REMOTE_CONNECT_TIMEOUT));

        Self {
            route,
            status,
            metrics,
            idle,
            on_busy: None,
            client,
            remote_client,
            retry_policy,
            health: UpstreamHealth::new(),
            max_multipart_body_bytes: DEFAULT_MAX_MULTIPART_BODY_BYTES,
            workload_routes: None,
        }
    }

    pub fn with_workload_routes(mut self, routes: Arc<WorkloadRoutes>) -> Self {
        self.workload_routes = Some(routes);
        self
    }

    /// `(workload, route)` for a path, per the engine's route table.
    fn match_route(&self, path: &str) -> Option<(String, String)> {
        let owned = |(w, r): (&str, &str)| (w.to_string(), r.to_string());
        match &self.workload_routes {
            Some(routes) => routes.matches(path).map(owned),
            None => EngineSurface::current().routes.matches(path).map(owned),
        }
    }

    fn is_generation(&self, route: &str) -> bool {
        match &self.workload_routes {
            Some(routes) => routes.is_generation(route),
            None => EngineSurface::current().routes.is_generation(route),
        }
    }

    pub fn with_on_busy(mut self, on_busy: Arc<dyn Fn() + Send + Sync>) -> Self {
        self.on_busy = Some(on_busy);
        self
    }

    /// Configures upstream retries, failover, and passive replica health cooldowns.
    pub fn with_retry_policy(mut self, policy: RetryPolicy) -> Self {
        self.client = build_http_client(Some(policy.connect_timeout));
        self.retry_policy = policy;
        self
    }

    /// Caps buffered multipart bodies. Zero keeps the current limit.
    pub fn with_multipart_limit(mut self, max_bytes: usize) -> Self {
        if max_bytes > 0 {
            self.max_multipart_body_bytes = max_bytes;
        }
        self
    }
}

pub async fn run_proxy(ctx: ProxyContext, mut shutdown: watch::Receiver<bool>) {
    let mut settings_rx = ctx.route.subscribe_settings();
    let mut active: Option<(TcpListener, String, u16)> = None;

    loop {
        if *shutdown.borrow() {
            break;
        }

        let desired = settings_rx.borrow_and_update().clone();
        let needs_bind = match &active {
            None => true,
            Some((_, cur_bind, cur_port)) => *cur_bind != desired.bind || *cur_port != desired.port,
        };

        if needs_bind {
            let bind_addr = format!("{}:{}", desired.bind, desired.port);
            let same_port_diff_bind = active.as_ref().is_some_and(|(_, cur_bind, cur_port)| {
                *cur_port == desired.port && *cur_bind != desired.bind
            });

            if same_port_diff_bind {
                // Release 127.0.0.1:P before binding 0.0.0.0:P, else EADDRINUSE.
                let old = active.take();
                match TcpListener::bind(&bind_addr).await {
                    Ok(listener) => {
                        record_bound_listener(&ctx, &listener).await;
                        active = Some((listener, desired.bind.clone(), desired.port));
                    }
                    Err(_) => {
                        ctx.route
                            .set_proxy_error(Some("port_in_use".to_string()))
                            .await;
                        if let Some((_, old_bind, old_port)) = old
                            && let Ok(restored) =
                                TcpListener::bind(format!("{old_bind}:{old_port}")).await
                        {
                            record_bound_listener(&ctx, &restored).await;
                            active = Some((restored, old_bind, old_port));
                        }
                    }
                }
            } else {
                // Bind new before dropping old. The port may be taken.
                match TcpListener::bind(&bind_addr).await {
                    Ok(listener) => {
                        record_bound_listener(&ctx, &listener).await;
                        active = Some((listener, desired.bind.clone(), desired.port));
                    }
                    Err(_) => {
                        ctx.route
                            .set_proxy_error(Some("port_in_use".to_string()))
                            .await;
                    }
                }
            }
        }

        let Some((ref listener, ref cur_bind, cur_port)) = active else {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                _ = settings_rx.changed() => {}
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
            }
            continue;
        };

        let pending_rebind = *cur_bind != desired.bind || cur_port != desired.port;
        let retry_sleep = tokio::time::sleep(Duration::from_secs(10));
        tokio::pin!(retry_sleep);

        loop {
            tokio::select! {
                accept_res = listener.accept() => {
                    let Ok((stream, peer_addr)) = accept_res else {
                        continue;
                    };
                    let conn_ctx = ctx.clone();
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let c = conn_ctx.clone();
                            async move {
                                Ok::<_, Infallible>(
                                    handle_request(c, peer_addr, req.map(BodyExt::boxed)).await,
                                )
                            }
                        });
                        let _ = auto::Builder::new(TokioExecutor::new())
                            .serve_connection_with_upgrades(io, svc)
                            .await;
                    });
                }
                _ = &mut retry_sleep, if pending_rebind => {
                    break;
                }
                _ = settings_rx.changed() => {
                    let next = settings_rx.borrow().clone();
                    if next.bind != *cur_bind || next.port != cur_port {
                        break;
                    }
                }
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        return;
                    }
                }
            }
        }
    }
}

async fn record_bound_listener(ctx: &ProxyContext, listener: &TcpListener) {
    ctx.route.set_proxy_error(None).await;
    if let Some(status) = &ctx.status
        && let Ok(local) = listener.local_addr()
    {
        status.on_bound(local);
    }
}

/// Returns true when the HTTP response `Content-Type` is `text/event-stream` (case-insensitive).
fn is_sse_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"))
        })
}

struct Target {
    authority: String,
    bearer: String,
    /// `None` for a remote LAN router.
    instance_id: Option<String>,
    in_flight: Option<Arc<AtomicUsize>>,
    meter: bool,
    /// Target model name when rewriting a companion alias.
    rewrite_model: Option<String>,
}

pub async fn handle_request(
    ctx: ProxyContext,
    peer_addr: SocketAddr,
    req: Request<ProxyBody>,
) -> Response<ProxyBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    // 1. Control endpoint: non-loopback gets 404. Never CORS.
    if path == "/kindling/status" {
        let Some(provider) = ctx
            .status
            .as_ref()
            .filter(|_| peer_addr.ip().is_loopback() && method == Method::GET)
        else {
            return empty_response(StatusCode::NOT_FOUND);
        };
        let status = provider.local_status().await;
        return json_response(StatusCode::OK, &status);
    }

    let settings = ctx.route.settings().await;
    let cors_origin = if settings.playground {
        let expected = portal_origin();
        req.headers()
            .get(ORIGIN)
            .and_then(|v| v.to_str().ok())
            .filter(|origin| *origin == expected.as_str())
            .map(str::to_string)
    } else {
        None
    };

    // Answer CORS preflight before API key auth (playground origins).
    if method == Method::OPTIONS
        && let Some(ref origin) = cors_origin
    {
        return cors_preflight_response(origin);
    }

    let mut resp = handle_non_status_request(ctx, settings, req).await;
    if let Some(ref origin) = cors_origin {
        attach_cors_headers(&mut resp, origin);
    }
    resp
}

async fn handle_non_status_request(
    ctx: ProxyContext,
    settings: DesiredSettings,
    req: Request<ProxyBody>,
) -> Response<ProxyBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    // 2. Public health endpoint (always unauthenticated).
    if path == "/health" && method == Method::GET {
        let resp = HealthResponse {
            status: "ok".to_string(),
            instances: ctx.route.health_instances().await,
        };
        return json_response(StatusCode::OK, &resp);
    }

    // 3. API key enforcement (LAN) and attribution (all modes).
    let keys = ctx.route.decoded_api_keys().await;
    let key_id = authenticate_key(req.headers(), &keys);
    if !is_loopback_bind(&settings.bind) && key_id.is_none() {
        return empty_response(StatusCode::UNAUTHORIZED);
    }

    let is_forwarded = req.headers().contains_key(HEADER_FORWARDED);

    // 4. Model discovery from local instances and remote routes.
    if path == "/v1/models" && method == Method::GET {
        let router = if is_forwarded {
            None
        } else {
            ctx.route.router().await
        };
        let remote = router.as_ref().map(|r| r.routes.as_slice()).unwrap_or(&[]);
        // Replicas and colliding local/remote entries are listed once.
        let mut seen = std::collections::HashSet::new();
        let mut data: Vec<Value> = effective_endpoints(ctx.route.endpoints().await, remote)
            .into_iter()
            .filter(|ep| seen.insert(ep.upstream.model_name.clone()))
            .map(|ep| endpoint_card(ep.upstream))
            .collect();
        data.extend(
            remote
                .iter()
                .filter(|r| seen.insert(r.model.clone()))
                .map(route_card),
        );
        return json_response(StatusCode::OK, &json!({"object": "list", "data": data}));
    }

    if let Some(raw_id) = path.strip_prefix("/v1/models/")
        && method == Method::GET
    {
        let decoded = percent_decode(raw_id);
        let router = if is_forwarded {
            None
        } else {
            ctx.route.router().await
        };
        let remote = router.as_ref().map(|r| r.routes.as_slice()).unwrap_or(&[]);
        let endpoints = effective_endpoints(ctx.route.endpoints().await, remote);
        if let Some(ep) = endpoints
            .into_iter()
            .find(|e| e.upstream.model_name == decoded)
        {
            return json_response(StatusCode::OK, &endpoint_card(ep.upstream));
        }
        if let Some(route) = remote.iter().find(|r| r.model == decoded) {
            return json_response(StatusCode::OK, &route_card(route));
        }
        return json_response(StatusCode::NOT_FOUND, &json!({"error": "model not found"}));
    }

    // 5. Realtime WebSocket proxy (501 when settings.realtime is false).
    if path == "/v1/realtime" && method == Method::GET {
        if !settings.realtime {
            return json_response(
                StatusCode::NOT_IMPLEMENTED,
                &json!({"error": "realtime is not available yet"}),
            );
        }
        return handle_realtime_request(ctx, key_id, req).await;
    }

    // 6. Workload endpoints plus routes engines advertise on `/v1/models`.
    let raw_endpoints = ctx.route.endpoints().await;
    ctx.health.prune(&raw_endpoints);
    let router = if is_forwarded {
        None
    } else {
        ctx.route.router().await
    };
    let all_remote = router.as_ref().map(|r| r.routes.as_slice()).unwrap_or(&[]);
    let all_endpoints = effective_endpoints(raw_endpoints, all_remote);
    let (workload, route_pattern, local_candidates): (String, String, Vec<LocalEndpoint>) =
        if let Some((w, pat)) = ctx.match_route(&path) {
            let candidates = all_endpoints
                .into_iter()
                .filter(|ep| {
                    serves_route(&ep.upstream, &w, &pat)
                        || advertised_route(&ep.upstream, &path).is_some()
                })
                .collect();
            (w, pat, candidates)
        } else {
            let mut matched_route: Option<String> = None;
            let mut matched_workload: Option<String> = None;
            let mut candidates = Vec::new();
            for ep in all_endpoints {
                if let Some(pat) = advertised_route(&ep.upstream, &path) {
                    if matched_route.is_none() {
                        matched_route = Some(pat);
                        matched_workload = Some(ep.upstream.workload.clone());
                    }
                    candidates.push(ep);
                }
            }
            let (Some(w), Some(pat)) = (matched_workload, matched_route) else {
                return json_response(StatusCode::NOT_FOUND, &json!({"error": "not found"}));
            };
            (w, pat, candidates)
        };

    let (router_key, remote_routes): (Option<String>, Vec<RouterRoute>) =
        if let Some(router) = router {
            let matched: Vec<RouterRoute> = router
                .routes
                .into_iter()
                .filter(|r| remote_serves_workload(r, &workload))
                .collect();
            (Some(router.key), matched)
        } else {
            (None, Vec::new())
        };

    if local_candidates.is_empty() && remote_routes.is_empty() {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"error": "no running instance for workload"}),
        );
    }

    let (parts, incoming_body) = req.into_parts();

    // Voice changes need a model unless defaulting to plain speech.
    let voice_write = is_voice_write(&parts.method, parts.uri.path());
    // A lone replica never absorbs an unknown voices model.
    let voices_named = route_pattern == "/v1/audio/voices"
        && parts
            .uri
            .query()
            .is_some_and(|q| !query_params(q, "model").is_empty());
    let sole = local_candidates.len() == 1
        && remote_routes.is_empty()
        && !voices_named
        && !local_candidates[0].is_companion()
        && !(voice_write && local_candidates[0].upstream.workload != "speech");

    let selected: SelectedTarget = if sole {
        let ep = &local_candidates[0];
        let body = if parts.method == Method::GET || parts.method == Method::HEAD {
            ForwardBody::Buffered(Bytes::new())
        } else {
            ForwardBody::Streaming(Some(incoming_body))
        };
        SelectedTarget {
            target: local_target(ep),
            local_model: Some(ep.upstream.model_name.clone()),
            affinity_key: None,
            body,
        }
    } else {
        match select_target(
            &parts,
            incoming_body,
            &route_pattern,
            &local_candidates,
            &remote_routes,
            router_key.as_deref(),
            &ctx.health,
            ctx.max_multipart_body_bytes,
        )
        .await
        {
            Ok(sel) => sel,
            Err(resp) => return resp,
        }
    };

    forward_to_upstream(
        ctx,
        selected,
        &local_candidates,
        route_pattern,
        key_id,
        parts,
    )
    .await
}

enum ForwardBody {
    Buffered(Bytes),
    Streaming(Option<ProxyBody>),
}

impl ForwardBody {
    fn is_replayable(&self) -> bool {
        matches!(self, Self::Buffered(_))
    }

    async fn take_for_target(
        &mut self,
        parts: &http::request::Parts,
        rewrite_model: Option<&str>,
    ) -> Option<(ProxyBody, Option<usize>)> {
        match self {
            Self::Buffered(bytes) => {
                if let Some(target_model) = rewrite_model
                    && !bytes.is_empty()
                    && let Some(rewritten) =
                        rewrite_body_model(&parts.headers, bytes, target_model).await
                {
                    let len = rewritten.len();
                    return Some((full_body(rewritten), Some(len)));
                }
                Some((full_body(bytes.clone()), None))
            }
            Self::Streaming(opt) => opt.take().map(|b| (b, None)),
        }
    }
}

struct SelectedTarget {
    target: Target,
    /// Resolved model name for local/cluster targets (enables failover).
    local_model: Option<String>,
    /// Extracted session/prompt-prefix affinity key for deterministic sticky failover.
    affinity_key: Option<String>,
    body: ForwardBody,
}

struct MetricsTrackingBody {
    inner: Incoming,
    metrics: Arc<MetricsStore>,
    meter: bool,
    instance_id: String,
    route: String,
    key_id: Option<String>,
    status: u16,
    started_at: Instant,
    req_start_epoch_ms: u64,
    track_streaming_metrics: bool,
    first_byte_ms: Option<u64>,
    sse_pending: Vec<u8>,
    busy_started: bool,
    finished: bool,
    _in_flight: Option<InFlightGuard>,
}

fn json_response<T: serde::Serialize>(status: StatusCode, payload: &T) -> Response<ProxyBody> {
    let bytes = serde_json::to_vec(payload)
        .map(Bytes::from)
        .unwrap_or_else(|_| Bytes::from_static(b"{\"error\":\"serialization failed\"}"));
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(full_body(bytes))
        .unwrap()
}

#[cfg(test)]
mod proxy_test;
