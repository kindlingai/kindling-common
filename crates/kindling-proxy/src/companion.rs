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
    /// Original served model name when forwarding a synthesized companion.
    pub(super) rewrite_model: Option<String>,
}

impl LocalEndpoint {
    pub(super) fn primary(upstream: Upstream) -> Self {
        Self {
            upstream,
            rewrite_model: None,
        }
    }

    pub(super) fn is_companion(&self) -> bool {
        self.rewrite_model.is_some()
    }
}

/// Expands local live upstreams into primary plus non-colliding companions.
pub(super) fn effective_endpoints(raw: Vec<Upstream>) -> Vec<LocalEndpoint> {
    let dedicated: HashSet<String> = raw.iter().map(|ep| ep.model_name.clone()).collect();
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
                companions.push(LocalEndpoint {
                    upstream: comp,
                    rewrite_model: Some(ep.model_name.clone()),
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
    out.insert("realtime".to_string(), Value::Bool(true));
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
pub(super) fn rewrite_body_model(headers: &HeaderMap, bytes: &[u8], model: &str) -> Option<Bytes> {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        rewrite_multipart_model(content_type, bytes, model)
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
            if let Some((k, v)) = pair.split_once('=')
                && k == "model"
                && !v.is_empty()
            {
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

pub(super) fn ensure_transcription_intent(path_and_query: &str) -> String {
    if path_and_query.contains('?') {
        format!("{path_and_query}&intent=transcription")
    } else {
        format!("{path_and_query}?intent=transcription")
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

pub(super) fn rewrite_multipart_model(
    content_type: &str,
    bytes: &[u8],
    model: &str,
) -> Option<Bytes> {
    let boundary = multer::parse_boundary(content_type).ok()?;
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let mut pos = find_bytes(bytes, delim_bytes, 0)?;

    loop {
        let after_delim = pos + delim_bytes.len();
        if bytes.get(after_delim..after_delim + 2) == Some(b"--") {
            return None;
        }
        let mut cursor = after_delim;
        while matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
            cursor += 1;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"\r\n") {
            cursor += 2;
        } else if bytes.get(cursor) == Some(&b'\n') {
            cursor += 1;
        } else {
            return None;
        }

        let (headers_end, body_start) = find_header_end(bytes, cursor)?;
        let headers = &bytes[cursor..headers_end];
        let (part_end, next_delim_pos) = find_next_boundary(bytes, body_start, delim_bytes)?;

        if is_model_headers(headers) {
            let mut out = Vec::with_capacity(bytes.len() - (part_end - body_start) + model.len());
            out.extend_from_slice(&bytes[..body_start]);
            out.extend_from_slice(model.as_bytes());
            out.extend_from_slice(&bytes[part_end..]);
            return Some(Bytes::from(out));
        }
        pos = next_delim_pos;
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|offset| start + offset)
}

fn find_header_end(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    if bytes.get(start..start + 2) == Some(b"\r\n") {
        return Some((start, start + 2));
    }
    if bytes.get(start) == Some(&b'\n') {
        return Some((start, start + 1));
    }
    let crlf = find_bytes(bytes, b"\r\n\r\n", start).map(|i| (i, i + 4));
    let lf = find_bytes(bytes, b"\n\n", start).map(|i| (i, i + 2));
    match (crlf, lf) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn find_next_boundary(bytes: &[u8], start: usize, delim: &[u8]) -> Option<(usize, usize)> {
    let mut search = start;
    while let Some(idx) = find_bytes(bytes, delim, search) {
        let part_end = if idx >= start + 2 && &bytes[idx - 2..idx] == b"\r\n" {
            Some(idx - 2)
        } else if idx > start && bytes[idx - 1] == b'\n' {
            Some(idx - 1)
        } else {
            None
        };
        let after = idx + delim.len();
        let valid_after = bytes.get(after..after + 2) == Some(b"--")
            || bytes.get(after..after + 2) == Some(b"\r\n")
            || matches!(bytes.get(after), Some(b'\n' | b' ' | b'\t'));
        if let Some(end) = part_end
            && valid_after
        {
            return Some((end, idx));
        }
        search = idx + 1;
    }
    None
}

fn is_model_headers(headers: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(headers) else {
        return false;
    };
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        if !name.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        let mut is_model = false;
        let mut has_filename = false;
        for param in val.split(';').skip(1) {
            let Some((k, v)) = param.trim().split_once('=') else {
                continue;
            };
            let k = k.trim();
            let v = v.trim().trim_matches('"');
            if k.eq_ignore_ascii_case("name") && v == "model" {
                is_model = true;
            } else if k.eq_ignore_ascii_case("filename") {
                has_filename = true;
            }
        }
        if is_model && !has_filename {
            return true;
        }
    }
    false
}
