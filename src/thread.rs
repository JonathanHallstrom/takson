use crate::limit::Limits;
use crate::node_counter::NodeCounter;
use crate::position::Position;
use crate::search::MAX_DEPTH;
use crate::search::node::NodeIndex;
use crate::search::tree::Tree;
use crate::tei::TeiOptions;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct SearcherCount {
    count: AtomicU32,
    completion: Mutex<()>,
}

impl SearcherCount {
    fn new() -> Self {
        Self {
            count: AtomicU32::new(0),
            completion: Mutex::new(()),
        }
    }

    fn start(&self, threads: u32) {
        self.count.store(threads + 1, Ordering::Release);
    }

    pub fn unregister_thread(&self) {
        let remaining = self.count.fetch_sub(1, Ordering::AcqRel);
        if remaining == 2 {
            atomic_wait::wake_all(&self.count);
        }
    }

    pub fn unregister_and_wait(&self) {
        let remaining = self.count.fetch_sub(1, Ordering::AcqRel);
        if remaining > 2 {
            self.wait_for(1);
        }
    }

    pub fn complete_search(&self, report: impl FnOnce()) {
        let _completion = self.completion.lock().unwrap();
        report();
        let count = self.count.fetch_sub(1, Ordering::AcqRel);
        assert_eq!(count, 1);
        atomic_wait::wake_all(&self.count);
    }

    pub fn wait(&self) {
        self.wait_for(0);
    }

    fn wait_for(&self, target: u32) {
        let mut count = self.count.load(Ordering::Acquire);
        while count > target {
            atomic_wait::wait(&self.count, count);
            count = self.count.load(Ordering::Acquire);
        }
    }
}

pub struct SharedContext {
    pub options: TeiOptions,
    start_time: Instant,
    limits: Limits,
    stopped: AtomicBool,
    counter: Arc<SearcherCount>,
    nodes: NodeCounter,
}

impl SharedContext {
    pub fn new() -> Self {
        let time = Instant::now();
        Self {
            options: Default::default(),
            start_time: time,
            limits: Limits::new(time),
            stopped: AtomicBool::new(false),
            counter: Arc::new(SearcherCount::new()),
            nodes: NodeCounter::new(1),
        }
    }

    pub fn init_search(&mut self, options: &TeiOptions, start_time: Instant, limits: Limits, threads: u32) {
        self.options = *options;
        self.start_time = start_time;
        self.limits = limits;
        self.stopped.store(false, Ordering::Relaxed);
        self.counter.start(threads);
        self.nodes.reset();
    }

    pub fn get_counter(&self) -> Arc<SearcherCount> {
        self.counter.clone()
    }

    pub fn is_searching(&self) -> bool {
        let _completion = self.counter.completion.lock().unwrap();
        self.counter.count.load(Ordering::Acquire) > 0
    }

    fn check_stop_soft(&self, nodes: usize, best_child_visits: usize, total_visits: usize) -> bool {
        if self.limits.should_stop_soft(nodes, best_child_visits, total_visits) {
            self.stopped.store(true, Ordering::Relaxed);
            return true;
        }

        false
    }

    fn check_stop_hard(&self, nodes: usize) -> bool {
        if self.limits.should_stop_hard(nodes) {
            self.stopped.store(true, Ordering::Relaxed);
            return true;
        }

        false
    }

    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.nodes.total()
    }

    #[must_use]
    pub fn elapsed(&self) -> f64 {
        self.start_time.elapsed().as_secs_f64()
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn has_stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}

pub struct ThreadData {
    pub id: u32,
    pub tree: Tree,
    pub root_pos: Position,
    pub pos: Position,
    pub key_history: Vec<u64>,
    pub root_key_history_len: usize,
    pub selection: Vec<NodeIndex>,
    pub shared: Option<Arc<SharedContext>>,
}

impl ThreadData {
    pub fn new(id: u32, tree_size_mib: usize) -> Self {
        Self {
            id,
            tree: Tree::new(tree_size_mib),
            root_pos: Position::startpos(),
            pos: Position::startpos(),
            key_history: Vec::with_capacity(1024),
            root_key_history_len: 0,
            selection: Vec::with_capacity(MAX_DEPTH as usize),
            shared: None,
        }
    }

    pub fn is_main_thread(&self) -> bool {
        self.id == 0
    }

    pub fn shared(&self) -> &SharedContext {
        self.shared.as_deref().unwrap()
    }

    #[must_use]
    pub fn check_stop_soft(&self, best_child_visits: usize, total_visits: usize) -> bool {
        self.shared()
            .check_stop_soft(self.nodes(), best_child_visits, total_visits)
    }

    #[must_use]
    pub fn check_stop_hard(&self) -> bool {
        self.shared().check_stop_hard(self.nodes())
    }

    pub fn inc_nodes(&mut self) {
        self.shared().nodes.increment(self.id as usize);
    }

    pub fn nodes(&self) -> usize {
        self.shared().nodes.get(self.id as usize)
    }
}
