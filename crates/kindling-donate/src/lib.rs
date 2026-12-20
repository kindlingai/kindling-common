use chrono::{Datelike, Local, Timelike};
use kindling_core::gpu::GpuProbe;
use kindling_core::guard::{MemoryReader, effective_headroom_bytes};
use kindling_core::idle::IdleTracker;
use kindling_core::machine::MachineProbe;
use kindling_core::proto::{DesiredDonate, DonateHours, DonateState, is_within_hours};
use serde::Deserialize;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, Notify, watch};

pub const DEFAULT_CAMPFIRE_URL: &str = "https://campfire.kindlingai.dev";
pub const IDLE_WINDOW: Duration = Duration::from_secs(600);
const GPU_IDLE_PCT: u8 = 10;
const LISTEN_EVERY: Duration = Duration::from_secs(600);
const LISTEN_SETTLE: Duration = Duration::from_secs(10);
const LISTEN_SAMPLE_GAP: Duration = Duration::from_secs(2);
const LISTEN_SAMPLES: usize = 3;
pub const DONATE_BUDGET: u64 = 8 * (1u64 << 30);
pub const EXLR8ENC_VRAM_MB: u64 = 4096;
pub const PAUSED_KILL_AFTER: Duration = Duration::from_secs(900);
const LOOP_INTERVAL: Duration = Duration::from_secs(5);
const RESTART_BACKOFF: Duration = Duration::from_secs(60);
const TOTAL_PERSIST_INTERVAL: Duration = Duration::from_secs(60);
const STOP_GRACE: Duration = Duration::from_secs(10);

pub fn campfire_url() -> String {
    #[cfg(debug_assertions)]
    if let Ok(val) = std::env::var("KINDLING_CAMPFIRE_URL")
        && !val.trim().is_empty()
    {
        return val.trim_end_matches('/').to_string();
    }
    DEFAULT_CAMPFIRE_URL.to_string()
}

pub trait DonateClock: Send + Sync {
    fn now_unix_s(&self) -> i64;
    fn local_minute_of_day(&self) -> u16;
    fn local_hour_key(&self) -> i64;
}

pub struct SystemDonateClock;

impl DonateClock for SystemDonateClock {
    fn now_unix_s(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    fn local_minute_of_day(&self) -> u16 {
        let now = Local::now();
        (now.hour() * 60 + now.minute()) as u16
    }

    fn local_hour_key(&self) -> i64 {
        let now = Local::now();
        (now.num_days_from_ce() as i64) * 24 + (now.hour() as i64)
    }
}

pub trait DonateIdle: Send + Sync {
    fn is_idle_for(&self, window: Duration) -> bool;
}

impl DonateIdle for IdleTracker {
    fn is_idle_for(&self, window: Duration) -> bool {
        IdleTracker::is_idle_for(self, window)
    }
}

pub trait DonateSupervisorView: Send + Sync {
    fn snapshot<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = DonateSupervisorSnapshot> + Send + 'a>>;
}

#[derive(Debug, Clone)]
pub struct DonateSupervisorSnapshot {
    pub active_budget_sum: u64,
    pub has_blocking_instance: bool,
    pub headroom_bytes: u64,
    pub total_memory_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct DonateTimings {
    pub loop_interval: Duration,
    pub idle_window: Duration,
    pub listen_every: Duration,
    pub listen_settle: Duration,
    pub listen_sample_gap: Duration,
    pub paused_kill_after: Duration,
    pub restart_backoff: Duration,
    pub total_persist_interval: Duration,
    pub stop_grace: Duration,
}

impl Default for DonateTimings {
    fn default() -> Self {
        Self {
            loop_interval: LOOP_INTERVAL,
            idle_window: IDLE_WINDOW,
            listen_every: LISTEN_EVERY,
            listen_settle: LISTEN_SETTLE,
            listen_sample_gap: LISTEN_SAMPLE_GAP,
            paused_kill_after: PAUSED_KILL_AFTER,
            restart_backoff: RESTART_BACKOFF,
            total_persist_interval: TOTAL_PERSIST_INTERVAL,
            stop_grace: STOP_GRACE,
        }
    }
}

enum BlockReason {
    Hours,
    Idle,
    DutyCycle,
    Memory,
    GpuBusy,
    Backoff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListenOutcome {
    Ok,
    Busy,
    NoProbe,
    Aborted,
}

fn read_persisted_total(dir: &Path) -> u64 {
    fs::read_to_string(dir.join("total"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

fn persist_total(dir: &Path, total: u64) -> anyhow::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join("total");
    let tmp = dir.join(format!("total.tmp.{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;
    f.write_all(format!("{total}\n").as_bytes())?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, &path)?;
    Ok(())
}

mod gate;
pub use gate::*;
