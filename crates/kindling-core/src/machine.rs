use crate::proto::MachineInventory;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};
use tokio::process::Command;

const GIB: f64 = (1u64 << 30) as f64;

#[derive(Debug, Clone, Deserialize)]
struct TesseraxMachineOutput {
    pub os: String,
    pub arch: String,
    pub device: String,
    pub backend: String,
    #[serde(default)]
    pub device_arch: String,
    #[serde(default)]
    pub driver: String,
    #[serde(default)]
    pub shares_host_memory: bool,
    pub device_memory_gb: f64,
    pub device_free_gb: Option<f64>,
    pub host_memory_gb: f64,
    pub host_available_gb: f64,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub ram_step: u64,
}

#[derive(Debug, Clone)]
pub struct MachineProbe {
    pub inventory: MachineInventory,
    pub device_free_bytes: Option<u64>,
    pub host_available_bytes: u64,
    pub supported: bool,
    /// The engine's machine class and RAM step in GiB.
    pub class: String,
    pub ram_step: u64,
}

pub fn gb_to_bytes(gb: f64) -> u64 {
    if !gb.is_finite() || gb <= 0.0 {
        return 0;
    }
    (gb * GIB).round() as u64
}

/// Backends supported for local model serving (includes CPU `"host"`).
pub fn is_supported_backend(backend: &str) -> bool {
    matches!(backend, "cuda" | "rocm" | "metal" | "intel" | "host")
}

/// GPU backends supported for Campfire encoding and idle donation.
pub fn is_supported_gpu_backend(backend: &str) -> bool {
    matches!(backend, "cuda" | "rocm" | "metal" | "intel")
}

/// Detects `metal`, `cuda`, `rocm`, `intel` or `host` without tesserax.
pub fn detect_backend_native() -> &'static str {
    detect_backend_from_fs(
        std::env::consts::OS,
        std::env::consts::ARCH,
        Path::new("/dev"),
        Path::new("/sys/class/drm"),
        &nvidia_smi_path(),
    )
}

fn nvidia_smi_path() -> PathBuf {
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        PathBuf::from(root).join("System32").join("nvidia-smi.exe")
    } else {
        PathBuf::from("/usr/bin/nvidia-smi")
    }
}

pub fn detect_backend_from_fs(
    os: &str,
    arch: &str,
    dev_dir: &Path,
    sys_drm_dir: &Path,
    nvidia_smi: &Path,
) -> &'static str {
    if os == "macos" && arch == "aarch64" {
        return "metal";
    }
    if os == "windows" {
        return if nvidia_smi.is_file() { "cuda" } else { "host" };
    }
    if os != "linux" {
        return "host";
    }

    // NVIDIA: `/dev/nvidia*` or `nvidia-smi`.
    if has_nvidia_device(dev_dir) || nvidia_smi.is_file() {
        return "cuda";
    }
    // AMD: `/dev/kfd`.
    if dev_dir.join("kfd").exists() {
        return "rocm";
    }
    // Intel: a `renderD*` node with PCI vendor `0x8086`.
    if has_intel_node(dev_dir, sys_drm_dir) {
        return "intel";
    }

    "host"
}

fn has_nvidia_device(dev_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dev_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("nvidia"))
    })
}

fn has_intel_node(dev_dir: &Path, sys_drm_dir: &Path) -> bool {
    let dri_dir = dev_dir.join("dri");
    let Ok(entries) = std::fs::read_dir(&dri_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name.starts_with("renderD") {
            continue;
        }
        let vendor_path = sys_drm_dir.join(&name).join("device").join("vendor");
        if let Ok(vendor) = std::fs::read_to_string(&vendor_path)
            && vendor.trim().eq_ignore_ascii_case("0x8086")
        {
            return true;
        }
    }
    false
}

pub fn parse_machine_json(json_str: &str, hostname: String) -> Result<MachineProbe> {
    let line = json_str
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .context("tesserax machine produced empty stdout")?;
    let parsed: TesseraxMachineOutput =
        serde_json::from_str(line).context("failed to parse tesserax machine JSON")?;

    let supported = is_supported_backend(&parsed.backend);
    let is_host = parsed.backend == "host";
    let shares_host_memory = parsed.shares_host_memory || is_host;
    let host_memory_bytes = gb_to_bytes(parsed.host_memory_gb);
    let raw_device_memory_bytes = gb_to_bytes(parsed.device_memory_gb);
    let device_memory_bytes = if is_host && raw_device_memory_bytes == 0 {
        host_memory_bytes
    } else {
        raw_device_memory_bytes
    };
    let host_available_bytes = gb_to_bytes(parsed.host_available_gb);
    let device_free_bytes = match parsed.device_free_gb.map(gb_to_bytes) {
        Some(df) if is_host => Some(df.min(host_available_bytes)),
        Some(df) => Some(df),
        None if is_host => Some(host_available_bytes),
        None => None,
    };
    let inventory = MachineInventory {
        hostname,
        os: parsed.os,
        arch: parsed.arch,
        device: parsed.device,
        backend: parsed.backend,
        device_arch: parsed.device_arch,
        driver: parsed.driver,
        shares_host_memory,
        device_memory_bytes,
        host_memory_bytes,
        class: (!parsed.class.is_empty()).then(|| parsed.class.clone()),
        ram_step: (parsed.ram_step > 0).then_some(parsed.ram_step),
    };

    Ok(MachineProbe {
        inventory,
        device_free_bytes,
        host_available_bytes,
        supported,
        class: parsed.class,
        ram_step: parsed.ram_step,
    })
}

pub fn get_hostname() -> String {
    System::host_name()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

const GPU_ENV_PASS_THROUGH: &[&str] = &[
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "ROCM_PATH",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "HSA_OVERRIDE_GFX_VERSION",
    "LD_LIBRARY_PATH",
    "ZE_AFFINITY_MASK",
    "ZE_ENABLE_PCI_ID_DEVICE_ORDER",
    "ZES_ENABLE_SYSMAN",
    "ONEAPI_DEVICE_SELECTOR",
    "OCL_ICD_FILENAMES",
    "SYCL_CACHE_PERSISTENT",
];

/// Windows start needs: loader, temp, shell lookups. Rest dropped.
#[cfg(windows)]
pub const WINDOWS_ENV_PASS_THROUGH: &[&str] = &[
    "SystemRoot",
    "SystemDrive",
    "windir",
    "TEMP",
    "TMP",
    "ComSpec",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "COMPUTERNAME",
    "ProgramData",
];

/// Only `HOME`, system `PATH`. Windows adds pass-throughs, `USERPROFILE`.
pub fn apply_base_env(cmd: &mut std::process::Command, home: &Path) {
    cmd.env_clear();
    cmd.env("HOME", home);
    #[cfg(unix)]
    cmd.env("PATH", "/usr/bin:/bin");
    #[cfg(windows)]
    {
        for var in WINDOWS_ENV_PASS_THROUGH {
            if let Some(val) = std::env::var_os(var) {
                cmd.env(var, val);
            }
        }
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let root = root.to_string_lossy();
        cmd.env("PATH", format!(r"{root}\System32;{root}"));
        cmd.env("USERPROFILE", home);
    }
}

pub fn apply_gpu_env_passthrough(cmd: &mut Command) {
    for var in GPU_ENV_PASS_THROUGH {
        if let Ok(val) = std::env::var(var)
            && !val.is_empty()
        {
            cmd.env(var, val);
        }
    }
}

/// P2P policy passed to `tesserax` children via env vars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pEnv {
    /// Default `true`. `false` sets `TESSERA_NO_P2P=1`.
    pub p2p: bool,
    /// Default `false`. `true` sets `TESSERA_P2P_SEED=1`.
    pub p2p_seed: bool,
}

impl Default for P2pEnv {
    fn default() -> Self {
        Self {
            p2p: true,
            p2p_seed: false,
        }
    }
}

impl P2pEnv {
    /// Layers explicit CLI flags (`--no-p2p`, `--p2p-seed`) over optional persisted settings.
    pub fn resolve(
        no_p2p_flag: bool,
        p2p_seed_flag: bool,
        settings_p2p: Option<bool>,
        settings_p2p_seed: Option<bool>,
    ) -> Self {
        let p2p = if no_p2p_flag {
            false
        } else {
            settings_p2p.unwrap_or(true)
        };
        let p2p_seed = if p2p_seed_flag {
            true
        } else if no_p2p_flag {
            false
        } else {
            settings_p2p_seed.unwrap_or(false)
        };
        Self { p2p, p2p_seed }
    }

    /// Reads peer-to-peer policy from `DesiredSettings`.
    pub fn from_desired_settings(settings: &crate::proto::DesiredSettings) -> Self {
        Self {
            p2p: settings.p2p.p2p_enabled(),
            p2p_seed: settings.p2p.p2p_seed_enabled(),
        }
    }
}

/// Runs `tesserax --cli-json` and returns its stdout.
pub async fn run_cli_json(bin: &Path, home: &Path) -> Result<Vec<u8>> {
    use std::process::Stdio;
    use std::time::Duration;

    let mut probe = Command::new(bin);
    apply_base_env(probe.as_std_mut(), home);
    probe
        .arg("--cli-json")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(10), probe.output())
        .await
        .context("--cli-json timed out")??;
    anyhow::ensure!(
        output.status.success(),
        "--cli-json exited with {}",
        output.status
    );
    Ok(output.stdout)
}

pub async fn require_loader_owner(bin: &Path, home: &Path) -> Result<PathBuf> {
    #[derive(Deserialize)]
    struct Surface {
        env: Vec<String>,
    }

    // Resolve the junction once: probe and launch same build.
    let bin = bin
        .canonicalize()
        .context("cannot resolve tesserax; pass its full path")?;
    let stdout = run_cli_json(&bin, home).await?;
    let surface: Surface = serde_json::from_slice(&stdout).context("invalid --cli-json output")?;
    anyhow::ensure!(
        surface
            .env
            .iter()
            .any(|name| name == "MODEL_LOADER_LOCAL_OWNER"),
        "--cli-json does not advertise MODEL_LOADER_LOCAL_OWNER"
    );
    Ok(bin)
}

/// The engine's pick for a v2 model, from `recipe --json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct V2Pick {
    pub name: String,
    pub class: String,
    pub ram_step: u64,
    pub chosen: Option<V2Chosen>,
    pub notes: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct V2Chosen {
    pub variant: String,
    pub role: Option<String>,
    pub kv_dtype: Option<String>,
    pub slots: Option<u64>,
    pub kv_cache_tokens: Option<u64>,
    pub max_model_len: Option<u64>,
    pub need_bytes: Option<u64>,
    /// The flat resolved recipe for this pick.
    pub recipe: Option<serde_json::Value>,
    pub layers: Vec<V2Layer>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct V2Layer {
    pub doc: String,
    pub path: String,
    pub source: String,
}

impl V2Pick {
    /// The chosen variant, or why nothing fits.
    pub fn choice(&self, model: &str) -> Result<&V2Chosen> {
        self.chosen.as_ref().with_context(|| {
            format!(
                "`{model}`: could not select a variant on {}: {}",
                self.class,
                notes_text(&self.notes)
            )
        })
    }
}

/// The engine's notes as plain words.
pub fn notes_text(notes: &[serde_json::Value]) -> String {
    let word = |v: &serde_json::Value| v.as_str().map_or_else(|| v.to_string(), str::to_string);
    let line = |n: &serde_json::Value| {
        let Some(map) = n.as_object() else {
            return word(n);
        };
        let kind = map.get("kind").map(word).unwrap_or_default();
        let rest: Vec<String> = map
            .iter()
            .filter(|(k, _)| *k != "kind")
            .map(|(k, v)| format!("{k} {}", word(v)))
            .collect();
        let kind = kind.replace('_', " ");
        match rest.is_empty() {
            true => kind,
            false => format!("{kind} ({})", rest.join(", ")),
        }
    };
    match notes.iter().map(line).collect::<Vec<_>>().join("; ") {
        s if s.is_empty() => "the engine did not say why".to_string(),
        s => s,
    }
}

/// Flat resolved v2 TOML omits nulls like the engine.
pub fn v2_recipe_toml(recipe: &serde_json::Value) -> Result<String> {
    use serde_json::Value;
    fn drop_nulls(v: &Value) -> Option<Value> {
        match v {
            Value::Null => None,
            Value::Array(items) => {
                Some(Value::Array(items.iter().filter_map(drop_nulls).collect()))
            }
            Value::Object(map) => Some(Value::Object(
                map.iter()
                    .filter_map(|(k, v)| Some((k.clone(), drop_nulls(v)?)))
                    .collect(),
            )),
            other => Some(other.clone()),
        }
    }
    let table = drop_nulls(recipe)
        .filter(Value::is_object)
        .context("the engine's resolved recipe is empty")?;
    toml::to_string(&table).context("the engine's resolved recipe is not valid TOML")
}

#[cfg(unix)]
pub fn disk_space_bytes(path: &Path) -> Option<(u64, u64)> {
    let stat = nix::sys::statvfs::statvfs(path).ok()?;
    let frsize = stat.fragment_size() as u128;
    let bavail = stat.blocks_available() as u128;
    let btotal = stat.blocks() as u128;
    let free = (frsize * bavail).min(u64::MAX as u128) as u64;
    let total = (frsize * btotal).min(u64::MAX as u128) as u64;
    Some((free, total))
}

#[cfg(unix)]
pub fn disk_free_bytes(path: &Path) -> u64 {
    disk_space_bytes(path).map_or(0, |(free, _)| free)
}

#[cfg(windows)]
pub fn disk_space_bytes(path: &Path) -> Option<(u64, u64)> {
    let abs = std::path::absolute(path).ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    longest_mount(
        &abs,
        disks
            .list()
            .iter()
            .map(|d| (d.mount_point(), (d.available_space(), d.total_space()))),
    )
}

#[cfg(windows)]
pub fn disk_free_bytes(path: &Path) -> u64 {
    disk_space_bytes(path).map_or(0, |(free, _)| free)
}

/// Value of the longest mount point prefixing `path`.
#[cfg(any(windows, test))]
fn longest_mount<'a, T>(path: &Path, mounts: impl Iterator<Item = (&'a Path, T)>) -> Option<T> {
    mounts
        .filter(|(mount, _)| path.starts_with(mount))
        .max_by_key(|(mount, _)| mount.components().count())
        .map(|(_, v)| v)
}

pub fn host_available_bytes() -> u64 {
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    sys.available_memory()
}

pub fn fallback_native_probe() -> MachineProbe {
    let backend = detect_backend_native().to_string();
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    let host_total = sys.total_memory();
    let host_avail = host_available_bytes();
    let shares_host_memory = matches!(backend.as_str(), "metal" | "host");
    MachineProbe {
        inventory: MachineInventory {
            hostname: get_hostname(),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            device: format!("{} (tesserax not installed)", backend),
            backend: backend.clone(),
            device_arch: String::new(),
            driver: String::new(),
            shares_host_memory,
            device_memory_bytes: if shares_host_memory { host_total } else { 0 },
            host_memory_bytes: host_total,
            class: None,
            ram_step: None,
        },
        device_free_bytes: None,
        host_available_bytes: host_avail,
        supported: false,
        class: String::new(),
        ram_step: 0,
    }
}

#[cfg(test)]
mod machine_test;
