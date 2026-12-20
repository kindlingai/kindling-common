use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Tracks active inference requests and when one last ran.
pub struct IdleTracker {
    in_flight: AtomicUsize,
    last_active_at: std::sync::Mutex<Instant>,
}

impl IdleTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            in_flight: AtomicUsize::new(0),
            last_active_at: std::sync::Mutex::new(Instant::now()),
        })
    }

    pub fn begin(self: &Arc<Self>) -> InFlightGuard {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_active_at.lock() {
            *guard = Instant::now();
        }
        InFlightGuard {
            tracker: Arc::clone(self),
            upstream: None,
        }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    pub fn idle_duration(&self) -> Duration {
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            return Duration::ZERO;
        }
        let last = self
            .last_active_at
            .lock()
            .map(|g| *g)
            .unwrap_or_else(|e| *e.into_inner());
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            return Duration::ZERO;
        }
        last.elapsed()
    }

    pub fn is_idle_for(&self, window: Duration) -> bool {
        self.idle_duration() >= window
    }
}

pub struct InFlightGuard {
    tracker: Arc<IdleTracker>,
    upstream: Option<Arc<AtomicUsize>>,
}

impl InFlightGuard {
    /// Also counts this request against one upstream until drop.
    pub fn count_upstream(mut self, counter: Option<Arc<AtomicUsize>>) -> Self {
        if let Some(c) = &counter {
            c.fetch_add(1, Ordering::SeqCst);
        }
        self.upstream = counter;
        self
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tracker.last_active_at.lock() {
            *guard = Instant::now();
        }
        self.tracker.in_flight.fetch_sub(1, Ordering::SeqCst);
        if let Some(c) = &self.upstream {
            c.fetch_sub(1, Ordering::SeqCst);
        }
    }
}
