use crate::eval::value::eval_value_qd;
use crate::limit::{Limits, SOFT_CHECK_INTERVAL};
use crate::movegen::MoveList;
use crate::position::{FlatCountOutcome, Position};
use crate::search::node::{NodeIndex, NodeUpdateContext};
use crate::search::tree::Tree;
use crate::takmove::Move;
use crate::tei::{TeiOptions, wdl_to_mu};
use arrayvec::ArrayVec;
use std::collections::HashSet;
use std::time::Instant;

mod history;
mod node;
mod tree;

pub const MAX_DEPTH: i32 = 255;

pub const DEFAULT_TREE_SIZE_MIB: usize = 64;

#[cfg(feature = "large_tree_support")]
pub const MAX_TREE_SIZE_MIB: usize = 67108864;
#[cfg(not(feature = "large_tree_support"))]
pub const MAX_TREE_SIZE_MIB: usize = 65536;

type PvList = ArrayVec<Move, { MAX_DEPTH as usize }>;

#[derive(Clone, Debug, Default)]
struct RootMove {
    pv: PvList,
    state: Option<GameState>,
    score: f32,
    d: f32,
}

pub struct Searcher {
    options: TeiOptions,
    tree: Tree,
    root_pos: Position,
    pos: Position,
    key_history: Vec<u64>,
    root_key_history_len: usize,
    iters: usize,
    selection: Vec<NodeIndex>,
}

impl Searcher {
    #[must_use]
    pub fn new(tree_size_mib: usize) -> Self {
        Self {
            options: Default::default(),
            tree: Tree::new(tree_size_mib),
            root_pos: Position::startpos(),
            pos: Position::startpos(),
            key_history: Vec::with_capacity(1024),
            root_key_history_len: 0,
            iters: 0,
            selection: Vec::with_capacity(MAX_DEPTH as usize),
        }
    }

    pub fn set_tree_size(&mut self, size_mib: usize) {
        self.tree.set_size(size_mib);
    }

    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.iters
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_search(
        &mut self,
        root_pos: &Position,
        new_key_history: &[u64],
        start_time: Instant,
        limits: Limits,
        max_depth: i32,
        moves_to_search: &[Move],
        moves_to_exclude: &HashSet<Move>,
        options: &TeiOptions,
    ) {
        const MAX_REPORT_INTERVAL: usize = 32768;

        self.root_pos = *root_pos;
        self.root_key_history_len = new_key_history.len();

        self.options = *options;

        self.key_history.clear();
        self.key_history.reserve(new_key_history.len() + MAX_DEPTH as usize);
        self.key_history.extend_from_slice(new_key_history);

        self.tree.init(options, root_pos, moves_to_search, moves_to_exclude);

        self.iters = 0;

        let mut depth_total = 0;
        let mut depth_max = 0;

        let mut average_depth = 0;

        let mut last_report_iter = 0;

        loop {
            let iter_idx = self.iters;

            self.reset_selection();

            let leaf = self.select_expand();

            assert!(!leaf.is_root());
            assert_eq!(leaf.half(), self.tree.active_half());

            let selection_depth = self.selection.len() - 1;

            let (u, d) = self.simulate(leaf);
            self.backprop(u, d);

            self.iters += 1;

            depth_total += selection_depth;
            depth_max = depth_max.max(selection_depth as i32);

            let new_average_depth = (depth_total as f64 / self.iters as f64).round() as i32;
            let should_report_depth = new_average_depth > average_depth;

            average_depth = average_depth.max(new_average_depth);

            if self.tree.root().is_terminal() {
                break;
            }

            if self.tree.root().visits == u32::MAX {
                println!("info string Max root visits reached");
                break;
            }

            if average_depth >= max_depth || self.check_limits(&limits) {
                break;
            }

            if !options.silent
                && !options.minimal
                && (should_report_depth || (iter_idx - last_report_iter).is_multiple_of(MAX_REPORT_INTERVAL))
            {
                self.report(start_time, self.iters, average_depth, depth_max);
                last_report_iter = iter_idx;
            }
        }

        if self.selection.capacity() > MAX_DEPTH as usize {
            self.selection.shrink_to_fit();
            self.selection.reserve(MAX_DEPTH as usize);
        }

        if !options.silent {
            self.final_report(start_time, self.iters, average_depth, depth_max);
        }
    }

    pub fn reset(&mut self) {
        self.tree.reset();
        self.tree.clear_history();
    }

    fn check_limits(&self, limits: &Limits) -> bool {
        if self.iters.is_multiple_of(SOFT_CHECK_INTERVAL) {
            let mut highest_score = f32::NEG_INFINITY;
            let mut second_highest_score = f32::NEG_INFINITY;
            let mut best_child_visits = 0;
            let mut total_visits = 0;

            for child_idx in self.tree.root().children() {
                let node = self.tree.node(child_idx);
                if node.visits > 0 && !node.is_excluded() {
                    total_visits += node.visits as usize;
                    let score = 1.0 - node.q();
                    if score > highest_score {
                        second_highest_score = highest_score;
                        highest_score = score;
                        best_child_visits = node.visits as usize;
                    } else if score > second_highest_score {
                        second_highest_score = score;
                    }
                }
            }

            if limits.should_stop_soft(
                self.iters,
                best_child_visits,
                total_visits,
                highest_score - second_highest_score,
            ) {
                return true;
            }
        } else if limits.should_stop_hard(self.iters) {
            return true;
        }

        false
    }

    fn final_report(&self, start_time: Instant, iters: usize, depth: i32, seldepth: i32) {
        let root_moves = self.report(start_time, iters, depth, seldepth);

        if self.options.report_root_stats && !self.options.silent && !self.options.minimal {
            println!();

            let root = self.tree.root();
            let state = match root.state {
                Some(state) if state != GameState::Ongoing => format!(" S: {:?}", state),
                _ => "".to_string(),
            };

            println!("info string root V: {}, Q: {:.04}{}", root.visits, root.q(), state);

            for child_idx in root.children() {
                let node = self.tree.node(child_idx);
                if node.is_excluded() {
                    break;
                }

                let (mu, q, d) = match node.visits > 0 {
                    true => {
                        let q = 1.0 - node.q();
                        let d = node.d();

                        let w = (q - d / 2.0).max(0.0);
                        let mu = wdl_to_mu(w, d, 1.0 - w - d);

                        (format!("{:+.2}", mu), format!("{:.4}", q), format!("{:.3}%", d * 100.0))
                    }
                    false => ("n/a".to_string(), "n/a".to_string(), "n/a".to_string()),
                };

                let state = match node.state {
                    Some(state) if state != GameState::Ongoing => format!(", S: {:?}", state.flip()),
                    _ => "".to_string(),
                };

                println!(
                    "info string {} V: {}, mu: {}, Q: {}, D: {}, P: {:.3}%{}",
                    node.mv.unwrap(),
                    node.visits,
                    mu,
                    q,
                    d,
                    node.policy * 100.0,
                    state
                );
            }

            println!();
        }

        if !self.tree.reused_tree() {
            let child_visits: usize = self
                .tree
                .root()
                .children()
                .map(|idx| self.tree.node(idx).visits as usize)
                .sum();
            assert_eq!(child_visits, self.tree.root().visits as usize);
        }

        println!("bestmove {}", root_moves[0].pv[0]);
    }

    fn report(&self, start_time: Instant, iters: usize, depth: i32, seldepth: i32) -> Vec<RootMove> {
        let mut pvs = Vec::new();
        self.gather_pvs(&mut pvs);

        let time = start_time.elapsed().as_secs_f64();
        let hashfull = self.tree.filled_permille();

        for (pv_idx, root_move) in pvs.iter().enumerate() {
            let score = root_move.score;

            let d = root_move.d;
            let w = (score - d / 2.0).max(0.0);

            let mu = (wdl_to_mu(w, d, 1.0 - w - d) * 100.0).round() as i32;

            let mut w = (1000.0 * w).round() as i32;
            let mut d = (1000.0 * d).round() as i32;
            let mut l = 1000 - w - d;

            if l < 0 {
                w = (w + d).min(1000);
                d = 0;
                l = 1000 - w;
            }

            let multipv = match self.options.multipv > 1 {
                true => format!(" multipv {}", pv_idx + 1),
                false => "".to_string(),
            };

            let score = match root_move.state {
                Some(GameState::Loss(plies)) if self.options.mate_scores => format!("mate {}", (plies + 2) / 2),
                Some(GameState::Win(plies)) if self.options.mate_scores => format!("mate {}", -(plies + 1) / 2),
                Some(GameState::Loss(plies)) if !self.options.mate_scores => format!("cp {}", 30000 - plies),
                Some(GameState::Win(plies)) if !self.options.mate_scores => format!("cp {}", -30000 + plies),
                _ => format!("cp {}", mu),
            };

            print!(
                "info{multipv} depth {depth} seldepth {seldepth} time {} nodes {} nps {} score {score} wdl {w} {d} {l} hashfull {} pv",
                (time * 1000.0) as usize,
                iters,
                (iters as f64 / time) as usize,
                hashfull
            );

            for &mv in root_move.pv.iter() {
                print!(" {}", mv);
            }

            println!();
        }

        pvs
    }

    fn gather_pvs(&self, dst: &mut Vec<RootMove>) {
        let count = self.options.multipv.min(self.tree.root().child_count as usize);
        dst.reserve(count);

        let mut excluded = MoveList::new();

        for _ in 0..count {
            let mut root_move = RootMove::default();

            let mut node = self.tree.root();
            loop {
                let mut best_child_idx = self.tree.root_idx();
                let mut best_child_q = f32::NEG_INFINITY;

                for child_idx in node.children() {
                    let child = self.tree.node(child_idx);

                    if child.visits == 0 || child.is_excluded() || excluded.contains(&child.mv.unwrap()) {
                        continue;
                    }

                    let q = match child.state {
                        Some(GameState::Win(plies)) => -1000.0 + plies as f32,
                        Some(GameState::Loss(plies)) => 1000.0 - plies as f32,
                        _ => 1.0 - child.q(),
                    };

                    if q > best_child_q {
                        best_child_idx = child_idx;
                        best_child_q = q;
                    }
                }

                if best_child_idx.is_root() {
                    break;
                }

                let best_child = self.tree.node(best_child_idx);

                if root_move.pv.is_empty() {
                    root_move.state = best_child.state;
                    root_move.score = 1.0 - best_child.q();
                    root_move.d = best_child.d();
                }

                if root_move.pv.try_push(best_child.mv.unwrap()).is_err() {
                    break;
                }

                if best_child.child_count == 0 {
                    break;
                }

                node = best_child;
            }

            // not enough children have visits
            if root_move.pv.is_empty() {
                break;
            }

            excluded.push(root_move.pv[0]);
            dst.push(root_move);
        }
    }

    #[must_use]
    fn select_expand(&mut self) -> NodeIndex {
        const ROOT_CPUCT: f32 = 1.9;
        const CPUCT: f32 = 1.0;

        let mut curr = self.tree.root_idx();
        loop {
            self.selection.push(curr);

            if !curr.is_root() {
                self.key_history.push(self.pos.key());
                self.pos.apply_move(self.tree.node(curr).mv.unwrap());
            }

            if self.tree.node(curr).is_terminal() {
                break;
            }

            if !curr.is_root()
                && self.tree.node(curr).child_count == 0
                && self.tree.node(curr).visits > 0
                && !self.tree.expand(&self.pos, curr)
            {
                self.tree.flip();
                self.reset_selection();
                curr = self.tree.root_idx();
                continue;
            }

            if self.tree.node(curr).child_count == 0 {
                break;
            }

            if !self.tree.copy_children_over(curr) {
                self.tree.flip();
                self.reset_selection();
                curr = self.tree.root_idx();
                continue;
            }

            let node = self.tree.node(curr);

            let cpuct = if curr.is_root() { ROOT_CPUCT } else { CPUCT };
            let fpu = if curr.is_root() { 1000.0 } else { node.q() };

            let e = {
                let mut e = cpuct;

                e *= (0.546 * (node.visits as f32 + 1.0).ln()).exp();
                e *= 1.0 + ((node.visits as f32 + 8192.0) / 8192.0).ln();
                e *= (0.44 - 1.44 * node.policy_entropy().max(0.0001).ln()).min(2.2);

                if node.visits > 1 {
                    e *= 1.0 + 0.85 * (node.q_variance().sqrt() * 5.0 - 1.0);
                }

                e
            };

            let mut proven_loss = true;
            let mut longest_loss = i16::MIN;

            let mut best_child = Default::default();
            let mut best_child_puct = f32::NEG_INFINITY;

            for child_idx in node.children() {
                let child = self.tree.node(child_idx);

                if let Some(GameState::Win(plies)) = child.state {
                    longest_loss = longest_loss.max(plies);
                } else {
                    proven_loss = false;
                }

                let q = if child.visits == 0 { fpu } else { 1.0 - child.q() };
                let puct = q + e * child.policy / (1 + child.visits) as f32;

                if puct > best_child_puct {
                    best_child = child_idx;
                    best_child_puct = puct;
                }
            }

            if proven_loss {
                self.tree.node_mut(curr).set_state(GameState::Loss(longest_loss + 1));
            }

            curr = best_child;
        }

        assert!(!curr.is_root());

        curr
    }

    #[must_use]
    fn simulate(&mut self, node_idx: NodeIndex) -> (f32, f32) {
        let node = self.tree.node_mut(node_idx);

        if node.state.is_none() {
            let state = check_game_state(&self.key_history, &self.pos, node.mv.unwrap());
            node.set_state(state);
        }

        node.state
            .and_then(GameState::u_d)
            .unwrap_or_else(|| eval_value_qd(&self.pos))
    }

    fn backprop(&mut self, u: f32, d: f32) {
        assert!(self.selection.len() > 1);

        let mut ctx = NodeUpdateContext::new(u, d);
        let mut child_state = GameState::Ongoing;

        let mut bonus = history::bonus(u);
        let mut stm = self.pos.stm();

        while let Some(node_idx) = self.selection.pop() {
            assert_eq!(node_idx.half(), self.tree.active_half());

            let node = self.tree.node_mut(node_idx);

            if let GameState::Loss(plies) = child_state {
                assert!(!matches!(node.state, Some(GameState::Loss(_))));
                node.set_state(GameState::Win(plies + 1));
            }

            node.update(&ctx);

            if node_idx.is_root() {
                break;
            }

            ctx.flip();
            child_state = node.state.unwrap();

            if child_state != GameState::Ongoing {
                bonus = 0;
            }

            bonus = -bonus;
            stm = stm.flip();

            if bonus != 0 {
                let mv = node.mv.unwrap();
                self.tree.update_history(stm, mv, bonus);
            }
        }
    }

    fn reset_selection(&mut self) {
        self.pos = self.root_pos;
        self.key_history.truncate(self.root_key_history_len);
        self.selection.clear();
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum GameState {
    Win(i16),
    Draw,
    Loss(i16),
    Ongoing,
}

impl GameState {
    #[must_use]
    fn is_terminal(self) -> bool {
        matches!(self, Self::Win(0) | Self::Loss(0) | Self::Draw)
    }

    #[must_use]
    fn u_d(self) -> Option<(f32, f32)> {
        match self {
            Self::Win(_) => Some((1.0, 0.0)),
            Self::Draw => Some((0.5, 1.0)),
            Self::Loss(_) => Some((0.0, 0.0)),
            Self::Ongoing => None,
        }
    }

    #[must_use]
    fn flip(self) -> Self {
        match self {
            Self::Win(plies) => Self::Loss(plies),
            Self::Loss(plies) => Self::Win(plies),
            _ => self,
        }
    }
}

// returns wins/losses from the perspective of the *position after the move*
fn check_game_state(key_history: &[u64], pos: &Position, prev_move: Move) -> GameState {
    // player we care about: the one that made the move
    let stm = pos.stm().flip();

    if pos.has_road(stm) {
        return GameState::Loss(0);
    }

    if pos.has_road(stm.flip()) {
        return GameState::Win(0);
    }

    match pos.count_flats() {
        FlatCountOutcome::None => {}
        FlatCountOutcome::Draw => return GameState::Draw,
        FlatCountOutcome::Win(color) => {
            return if color == stm {
                GameState::Loss(0)
            } else {
                GameState::Win(0)
            };
        }
    }

    if prev_move.is_spread() {
        let mut repetitions = 0;
        for &key in key_history.iter().rev() {
            if key == pos.key() {
                repetitions += 1;
                if repetitions == 2 {
                    return GameState::Draw;
                }
            }
        }
    }

    GameState::Ongoing
}
