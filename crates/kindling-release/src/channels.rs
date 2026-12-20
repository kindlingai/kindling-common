use crate::keys::{ReleaseKeyring, verify_manifest_signature};
use anyhow::{Context, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

pub const COMPONENT_TESSERAX: &str = "tesserax";
pub const COMPONENT_MODEL_LOADER: &str = "model-loader";
pub const COMPONENT_MENTAT: &str = "mentat";
pub const COMPONENT_EXLR8ENC: &str = "exlr8enc";
pub const COMPONENT_REALMARK: &str = "realmark";

pub const ALLOWED_COMPONENTS: &[&str] = &[
    COMPONENT_TESSERAX,
    COMPONENT_MODEL_LOADER,
    COMPONENT_MENTAT,
    COMPONENT_EXLR8ENC,
    COMPONENT_REALMARK,
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentManifest {
    pub name: String,
    pub version: String,
    pub assets: BTreeMap<String, ComponentAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentAsset {
    pub url: String,
    pub sha256: String,
    pub bin: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, alias = "bins", skip_serializing_if = "Option::is_none")]
    pub files: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256s: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetFormat {
    Raw,
    TarGz,
}

impl ComponentAsset {
    pub fn resolved_format(&self) -> Result<AssetFormat, ComponentError> {
        match self.format.as_deref().map(str::trim) {
            Some("raw") => Ok(AssetFormat::Raw),
            Some("tar.gz") | Some("tgz") => Ok(AssetFormat::TarGz),
            Some(other) => Err(ComponentError::Invalid(format!(
                "unsupported component asset format `{other}`"
            ))),
            None => {
                let path_part = self.url.split('?').next().unwrap_or(&self.url);
                if path_part.ends_with(".tar.gz") || path_part.ends_with(".tgz") {
                    Ok(AssetFormat::TarGz)
                } else {
                    Ok(AssetFormat::Raw)
                }
            }
        }
    }

    pub fn target_files(&self) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(ref files) = self.files {
            for f in files {
                if !out.contains(&f.as_str()) {
                    out.push(f.as_str());
                }
            }
        }
        if !out.contains(&self.bin.as_str()) {
            out.insert(0, self.bin.as_str());
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentChannelPointer {
    pub name: String,
    pub version: String,
}

#[derive(Debug)]
pub enum ComponentError {
    Unsupported(String),
    Invalid(String),
    Other(anyhow::Error),
}

impl ComponentError {
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
    }
}

impl fmt::Display for ComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "unsupported component: {msg}"),
            Self::Invalid(msg) => write!(f, "invalid component: {msg}"),
            Self::Other(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ComponentError {}

pub fn is_allowed_component_name(name: &str) -> bool {
    matches!(
        name,
        COMPONENT_TESSERAX
            | COMPONENT_MODEL_LOADER
            | COMPONENT_MENTAT
            | COMPONENT_EXLR8ENC
            | COMPONENT_REALMARK
    )
}

pub fn is_valid_component_version(version: &str) -> bool {
    if version.is_empty()
        || version.len() > 64
        || version == "."
        || version == ".."
        || version.contains("..")
    {
        return false;
    }
    version
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn is_supported_component_backend(backend: &str) -> bool {
    matches!(
        backend,
        "cuda" | "rocm" | "metal" | "intel" | "host" | "cpu"
    )
}

/// Latest signed version of `name` on `channel`.
pub async fn resolve_channel_version(
    client: &Client,
    portal_url: &str,
    name: &str,
    channel: &str,
    keyring: &ReleaseKeyring,
) -> Result<String, ComponentError> {
    if !is_allowed_component_name(name) {
        return Err(ComponentError::Invalid(format!(
            "unknown component `{name}`"
        )));
    }
    if !matches!(channel, "stable" | "canary") {
        return Err(ComponentError::Invalid(format!(
            "unsupported component channel `{channel}`"
        )));
    }

    let base = portal_url.trim_end_matches('/');
    let ptr_url = format!("{base}/dl/components/{name}/{channel}.json");
    let sig_url = format!("{base}/dl/components/{name}/{channel}.json.sig");

    let ptr_bytes = client
        .get(&ptr_url)
        .send()
        .await
        .with_context(|| format!("failed to fetch {ptr_url}"))
        .map_err(ComponentError::Other)?
        .error_for_status()
        .with_context(|| format!("non-success status from {ptr_url}"))
        .map_err(ComponentError::Other)?
        .bytes()
        .await
        .map_err(|e| ComponentError::Other(anyhow!(e)))?;

    let sig_b64 = client
        .get(&sig_url)
        .send()
        .await
        .with_context(|| format!("failed to fetch {sig_url}"))
        .map_err(ComponentError::Other)?
        .error_for_status()
        .with_context(|| format!("non-success status from {sig_url}"))
        .map_err(ComponentError::Other)?
        .text()
        .await
        .map_err(|e| ComponentError::Other(anyhow!(e)))?;

    verify_manifest_signature(&ptr_bytes, &sig_b64, keyring)
        .map_err(|e| ComponentError::Invalid(e.to_string()))?;

    let ptr: ComponentChannelPointer = serde_json::from_slice(&ptr_bytes).map_err(|e| {
        ComponentError::Invalid(format!("failed to parse component channel pointer: {e}"))
    })?;
    if ptr.name != name {
        return Err(ComponentError::Invalid(format!(
            "channel pointer name `{}` does not match `{name}`",
            ptr.name
        )));
    }
    if !is_valid_component_version(&ptr.version) {
        return Err(ComponentError::Invalid(format!(
            "invalid component version `{}` in channel pointer",
            ptr.version
        )));
    }
    Ok(ptr.version)
}

/// [`resolve_channel_version`], with `canary` falling back to `stable`.
pub async fn channel_version_fallback(
    client: &Client,
    portal_url: &str,
    name: &str,
    channel: &str,
    keyring: &ReleaseKeyring,
) -> Result<String, ComponentError> {
    match resolve_channel_version(client, portal_url, name, channel, keyring).await {
        Ok(v) => Ok(v),
        Err(_) if channel == "canary" => {
            resolve_channel_version(client, portal_url, name, "stable", keyring).await
        }
        Err(err) => Err(err),
    }
}

/// Channel version with `stable` fallback, or `fallback` if unreachable.
pub async fn component_channel_fallback(
    client: &Client,
    portal_url: &str,
    name: &str,
    channel: &str,
    fallback: &str,
    keyring: &ReleaseKeyring,
) -> String {
    match channel_version_fallback(client, portal_url, name, channel, keyring).await {
        Ok(ver) => ver,
        Err(_) => fallback.to_string(),
    }
}
