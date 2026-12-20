use crate::machine::MachineProbe;
use crate::proto::InstanceKnobs;
use std::path::Path;

pub const GIB: u64 = 1u64 << 30;
pub const CGROUP_EXTRA_BYTES: u64 = 2 * GIB;

pub trait MemoryReader: Send + Sync {
    fn host_available_bytes(&self) -> u64;
}

pub struct SysinfoMemoryReader;

impl MemoryReader for SysinfoMemoryReader {
    fn host_available_bytes(&self) -> u64 {
        crate::machine::host_available_bytes()
    }
}

pub trait DiskReader: Send + Sync {
    fn disk_free_bytes(&self, path: &Path) -> u64;
}

pub struct StatvfsDiskReader;

impl DiskReader for StatvfsDiskReader {
    fn disk_free_bytes(&self, path: &Path) -> u64 {
        crate::machine::disk_free_bytes(path)
    }
}

pub fn knob_args(knobs: &InstanceKnobs) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(max_len) = knobs.max_model_len {
        args.extend(["--max-model-len".into(), max_len.to_string()]);
    }
    if let Some(slots) = knobs.slots {
        args.extend(["--slots".into(), slots.to_string()]);
    }
    if let Some(name) = &knobs.served_model_name {
        args.extend(["--served-model-name".into(), name.clone()]);
    }
    if let Some(kv) = knobs.kv_cache_tokens {
        args.extend(["--kv-cache-tokens".into(), kv.to_string()]);
    }
    if let Some(effort) = &knobs.default_reasoning_effort {
        args.extend(["--default-reasoning-effort".into(), effort.clone()]);
    }
    args
}

pub fn mentat_cluster_args(
    addr: &str,
    group: &str,
    ranks: u32,
    head: &str,
    shape: &str,
    peer_port: u16,
) -> Vec<String> {
    let mut args = vec![
        "--mentat".into(),
        addr.into(),
        "--group".into(),
        group.into(),
        "--ranks".into(),
        ranks.to_string(),
    ];
    for (flag, value) in [("--head", head.trim()), ("--mentat-shape", shape.trim())] {
        if !value.is_empty() {
            args.extend([flag.into(), value.into()]);
        }
    }
    if peer_port > 0 {
        args.extend(["--peer-port".into(), peer_port.to_string()]);
    }
    args
}

pub fn effective_headroom_bytes(headroom_bytes: u64, probe: &MachineProbe) -> u64 {
    if probe.inventory.backend == "metal" {
        let os_reserved = probe
            .inventory
            .host_memory_bytes
            .saturating_sub(probe.inventory.device_memory_bytes);
        headroom_bytes.saturating_sub(os_reserved)
    } else {
        headroom_bytes
    }
}

pub fn effective_free_bytes(probe: &MachineProbe) -> u64 {
    // Unified non-Metal: the lower of device and host free.
    if probe.inventory.shares_host_memory && probe.inventory.backend != "metal" {
        match probe.device_free_bytes {
            Some(df) => df.min(probe.host_available_bytes),
            None => probe.host_available_bytes,
        }
    } else if probe.inventory.shares_host_memory {
        probe
            .device_free_bytes
            .unwrap_or(probe.host_available_bytes)
    } else {
        probe
            .device_free_bytes
            .unwrap_or(probe.inventory.device_memory_bytes)
    }
}

#[cfg(test)]
mod guard_test;
