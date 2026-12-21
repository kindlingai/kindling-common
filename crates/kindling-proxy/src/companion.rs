use super::*;
use std::collections::HashSet;

const LLM_CARD_KEYS: &[&str] = &[
    "chat",
    "tools",
    "reasoning",
    "guided",
    "context_length",
    "max_model_len",
    "slots",
    "kv_cache_tokens",
    "default_sampling",
    "default_reasoning_effort",
    "default_thinking_budget",
    "vision",
    "vision_model",
    "audio",
    "audio_model",
    "object",
    "owned_by",
    "created",
];

const BASE_CARD_KEYS: &[&str] = &["object", "owned_by", "created"];

/// Effective local endpoint, either primary or synthesized live companion.
#[derive(Clone)]
pub(super) struct LocalEndpoint {
    pub(super) upstream: Upstream,
    pub(super) companion: bool,
    /// Backing live model name when rewriting a legacy companion.
    pub(super) rewrite_model: Option<String>,
}

impl LocalEndpoint {
    pub(super) fn primary(upstream: Upstream) -> Self {
        Self {
            upstream,
            companion: false,
            rewrite_model: None,
        }
    }

    pub(super) fn is_companion(&self) -> bool {
        self.companion
    }
}

fn advertises_companion(ep: &Upstream, alias: &str) -> bool {
    ep.model_card
        .as_ref()
        .and_then(|c| c.get("companion_models"))
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(alias)))
}

/// Expands local live upstreams into primary plus non-colliding companions.
pub(super) fn effective_endpoints(
    raw: Vec<Upstream>,
    remote_routes: &[RouterRoute],
) -> Vec<LocalEndpoint> {
    let mut dedicated: HashSet<String> = raw.iter().map(|ep| ep.model_name.clone()).collect();
    dedicated.extend(remote_routes.iter().map(|r| r.model.clone()));
    let mut companions = Vec::new();
    for ep in &raw {
        if ep.workload != kindling_core::recipe::LIVE_WORKLOAD {
            continue;
        }
        let caps = ModelCapabilities::from_upstream(ep);
        let built = [
            Some(llm_companion(ep)),
            stt_companion(ep, caps),
            tts_companion(ep, caps),
        ];
        for comp in built.into_iter().flatten() {
            if !dedicated.contains(&comp.model_name) {
                let rewrite_model = if advertises_companion(ep, &comp.model_name) {
                    None
                } else {
                    Some(ep.model_name.clone())
                };
                companions.push(LocalEndpoint {
                    upstream: comp,
                    companion: true,
                    rewrite_model,
                });
            }
        }
    }
    let mut out: Vec<LocalEndpoint> = raw.into_iter().map(LocalEndpoint::primary).collect();
    out.extend(companions);
    out
}

fn clone_backing(
    ep: &Upstream,
    model_name: String,
    workload: &str,
    model_card: Option<Value>,
) -> Upstream {
    Upstream {
        instance_id: ep.instance_id.clone(),
        model_name,
        workload: workload.to_string(),
        authority: ep.authority.clone(),
        bearer: ep.bearer.clone(),
        model_card,
        in_flight: Arc::clone(&ep.in_flight),
        meter: ep.meter,
        sticky: ep.sticky,
    }
}

fn copy_base_card(src: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    for &key in BASE_CARD_KEYS {
        if let Some(val) = src.get(key) {
            out.insert(key.to_string(), val.clone());
        }
    }
    out.entry("object".to_string())
        .or_insert_with(|| Value::String("model".to_string()));
    out.entry("owned_by".to_string())
        .or_insert_with(|| Value::String("kindling".to_string()));
    out
}

fn llm_name(model_name: &str) -> String {
    match model_name.strip_suffix("-live") {
        Some(stripped) if !stripped.is_empty() => stripped.to_string(),
        _ => format!("{model_name}-llm"),
    }
}

fn map_asr_name(raw: &str) -> &str {
    match raw {
        "nemotron_asr_stream" => "nemotron-3.5-asr-0.6b",
        other => other,
    }
}

fn llm_companion(ep: &Upstream) -> Upstream {
    let card = ep
        .model_card
        .as_ref()
        .and_then(Value::as_object)
        .map(|src| {
            let mut out = serde_json::Map::new();
            for &key in LLM_CARD_KEYS {
                if let Some(val) = src.get(key) {
                    out.insert(key.to_string(), val.clone());
                }
            }
            out.entry("object".to_string())
                .or_insert_with(|| Value::String("model".to_string()));
            out.entry("owned_by".to_string())
                .or_insert_with(|| Value::String("kindling".to_string()));
            Value::Object(out)
        });
    clone_backing(ep, llm_name(&ep.model_name), "llm", card)
}

fn stt_companion(ep: &Upstream, caps: ModelCapabilities) -> Option<Upstream> {
    if !caps.transcribe {
        return None;
    }
    let src = ep.model_card.as_ref()?.as_object()?;
    let raw = src
        .get("stream_asr_model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let name = map_asr_name(raw);
    if name == ep.model_name {
        return None;
    }
    let mut out = copy_base_card(src);
    if caps.realtime {
        out.insert("realtime".to_string(), Value::Bool(true));
    }
    out.insert("transcribe".to_string(), Value::Bool(true));
    for (key, val) in src {
        if key.starts_with("stream_asr_") {
            out.insert(key.clone(), val.clone());
        }
    }
    if let Some(vad) = src.get("vad") {
        out.insert("vad".to_string(), vad.clone());
    }
    Some(clone_backing(
        ep,
        name.to_string(),
        "transcribe",
        Some(Value::Object(out)),
    ))
}

fn tts_companion(ep: &Upstream, caps: ModelCapabilities) -> Option<Upstream> {
    if !caps.speech {
        return None;
    }
    let src = ep.model_card.as_ref()?.as_object()?;
    let name = src
        .get("speech_model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    if name == ep.model_name {
        return None;
    }
    let mut out = copy_base_card(src);
    out.insert("speech".to_string(), Value::Bool(true));
    for key in ["speech_model", "sample_rate", "codebooks"] {
        if let Some(val) = src.get(key) {
            out.insert(key.to_string(), val.clone());
        }
    }
    Some(clone_backing(
        ep,
        name.to_string(),
        "speech",
        Some(Value::Object(out)),
    ))
}

/// Rewrites `model` in a JSON or multipart body when present.
pub(super) async fn rewrite_body_model(
    headers: &HeaderMap,
    bytes: &Bytes,
    model: &str,
) -> Option<Bytes> {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        rewrite_multipart_model(content_type, bytes.clone(), model).await
    } else {
        rewrite_json_model(bytes, model)
    }
}

pub(super) fn rewrite_json_model(bytes: &[u8], model: &str) -> Option<Bytes> {
    let mut val: Value = serde_json::from_slice(bytes).ok()?;
    let obj = val.as_object_mut()?;
    obj.get("model").and_then(Value::as_str)?;
    obj.insert("model".to_string(), Value::String(model.to_string()));
    serde_json::to_vec(&val).ok().map(Bytes::from)
}

pub(super) fn rewrite_query_model(path_and_query: &str, model: &str) -> String {
    let Some((path, query)) = path_and_query.split_once('?') else {
        return path_and_query.to_string();
    };
    let encoded = percent_encode(model);
    let mut changed = false;
    let pairs: Vec<String> = query
        .split('&')
        .map(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if percent_decode(k) == "model" && !v.is_empty() {
                changed = true;
                format!("model={encoded}")
            } else {
                pair.to_string()
            }
        })
        .collect();
    if changed {
        format!("{path}?{}", pairs.join("&"))
    } else {
        path_and_query.to_string()
    }
}

pub(super) fn rewrite_realtime_query(
    path_and_query: &str,
    rewrite_model: Option<&str>,
    force_transcription: bool,
) -> String {
    let (path, query) = path_and_query
        .split_once('?')
        .unwrap_or((path_and_query, ""));
    let mut pairs = Vec::new();
    let mut has_intent = false;
    let mut changed = false;
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let dk = percent_decode(k);
        if dk == "model" && !v.is_empty() {
            let val = rewrite_model
                .map(percent_encode)
                .unwrap_or_else(|| v.to_string());
            let next = format!("model={val}");
            changed |= next != pair;
            pairs.push(next);
        } else if dk == "intent" {
            has_intent = true;
            let next = format!("intent={}", percent_encode(&percent_decode(v)));
            changed |= next != pair;
            pairs.push(next);
        } else {
            pairs.push(pair.to_string());
        }
    }
    if force_transcription && !has_intent {
        changed = true;
        pairs.push("intent=transcription".to_string());
    }
    if !changed {
        path_and_query.to_string()
    } else if pairs.is_empty() {
        path.to_string()
    } else {
        format!("{path}?{}", pairs.join("&"))
    }
}

fn percent_encode(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

pub(super) async fn rewrite_multipart_model(
    content_type: &str,
    bytes: Bytes,
    model: &str,
) -> Option<Bytes> {
    let boundary = multer::parse_boundary(content_type).ok()?;
    let byte_stream = stream::once(async move { Ok::<Bytes, std::io::Error>(bytes) });
    let mut multipart = multer::Multipart::new(byte_stream, boundary.clone());
    let mut out = Vec::new();
    let mut rewritten = false;

    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let is_model = field.name() == Some("model") && field.file_name().is_none();
                out.extend_from_slice(b"--");
                out.extend_from_slice(boundary.as_bytes());
                out.extend_from_slice(b"\r\n");
                for (name, value) in field.headers() {
                    if is_model && name == CONTENT_LENGTH {
                        continue;
                    }
                    out.extend_from_slice(name.as_str().as_bytes());
                    out.extend_from_slice(b": ");
                    out.extend_from_slice(value.as_bytes());
                    out.extend_from_slice(b"\r\n");
                }
                out.extend_from_slice(b"\r\n");
                let raw = field.bytes().await.ok()?;
                if is_model {
                    rewritten = true;
                    out.extend_from_slice(model.as_bytes());
                } else {
                    out.extend_from_slice(&raw);
                }
                out.extend_from_slice(b"\r\n");
            }
            Ok(None) => break,
            Err(_) => return None,
        }
    }

    if !rewritten {
        return None;
    }
    out.extend_from_slice(b"--");
    out.extend_from_slice(boundary.as_bytes());
    out.extend_from_slice(b"--\r\n");
    Some(Bytes::from(out))
}
