use std::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct CounterShard {
    value: AtomicUsize,
}

impl CounterShard {
    #[must_use]
    fn new() -> Self {
        Self {
            value: AtomicUsize::new(0),
        }
    }

    fn increment(&self) {
        let count = self.value.load(Ordering::Relaxed);
        self.value.store(count + 1, Ordering::Relaxed);
    }

    #[must_use]
    fn load(&self) -> usize {
        self.value.load(Ordering::Relaxed)
    }

    fn reset(&mut self) {
        self.value.store(0, Ordering::Relaxed);
    }
}

pub struct NodeCounter {
    counters: Box<[CounterShard]>,
}

unsafe impl Sync for NodeCounter {}

impl NodeCounter {
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            counters: std::iter::from_fn(|| Some(CounterShard::new()))
                .take(count)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    pub fn increment(&self, id: usize) {
        self.counters[id].increment();
    }

    #[must_use]
    pub fn get(&self, id: usize) -> usize {
        self.counters[id].load()
    }

    #[must_use]
    pub fn total(&self) -> usize {
        self.counters.iter().map(CounterShard::load).sum()
    }

    pub fn reset(&mut self) {
        for counter in self.counters.iter_mut() {
            counter.reset();
        }
    }

    pub fn resize(&mut self, count: usize) {
        self.counters = std::iter::from_fn(|| Some(CounterShard::new()))
            .take(count)
            .collect::<Vec<_>>()
            .into_boxed_slice();
    }
}
