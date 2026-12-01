use crate::core::Color;
use crate::eval::policy::PolicyContext;
use crate::eval::value::eval_value_qd;
use crate::movegen::{MoveList, generate_moves};
use crate::position::Position;
use crate::search::history::History;
use crate::search::node::{Node, NodeIndex};
use crate::takmove::Move;
use crate::tei::TeiOptions;
use std::collections::HashSet;
use std::ops::{Index, IndexMut, Range};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TreeHalf {
    A = 0,
    B = 1,
}

impl TreeHalf {
    #[must_use]
    pub const fn root(self) -> NodeIndex {
        NodeIndex::new(self, 0)
    }

    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }
}

impl<T> Index<TreeHalf> for [T; 2] {
    type Output = T;

    fn index(&self, index: TreeHalf) -> &Self::Output {
        // SAFETY: only implemented for arrays of the correct length
        unsafe { self.get_unchecked(index as usize) }
    }
}

impl<T> IndexMut<TreeHalf> for [T; 2] {
    fn index_mut(&mut self, index: TreeHalf) -> &mut Self::Output {
        // SAFETY: only implemented for arrays of the correct length
        unsafe { self.get_unchecked_mut(index as usize) }
    }
}

#[must_use]
fn calc_node_count(mib: usize) -> usize {
    mib * 1024 * 1024 / size_of::<Node>()
}

pub struct Tree {
    active_half: TreeHalf,
    tree: [Vec<Node>; 2],
    root_pos: Position,
    value_policy: bool,
    reused_tree: bool,
    history: History,
}

impl Tree {
    #[must_use]
    pub fn new(size_mib: usize) -> Self {
        let size = calc_node_count(size_mib) / 2;
        Self {
            active_half: TreeHalf::A,
            tree: [Vec::with_capacity(size), Vec::with_capacity(size)],
            root_pos: Position::startpos(),
            value_policy: false,
            reused_tree: false,
            history: History::new(),
        }
    }

    pub fn set_size(&mut self, size_mib: usize) {
        for half in self.tree.iter_mut() {
            half.clear();
            half.shrink_to_fit();
        }

        let size = calc_node_count(size_mib) / 2;

        for half in self.tree.iter_mut() {
            *half = Vec::with_capacity(size);
        }
    }

    pub fn reset(&mut self) {
        self.active_half = TreeHalf::A;
        for half in self.tree.iter_mut() {
            half.clear();
        }
    }

    pub fn init(&mut self, options: &TeiOptions, root_pos: &Position, root_moves: &[Move]) {
        self.value_policy = options.value_policy;
        self.reused_tree = true;

        let prev_pos = self.root_pos;
        if !self.try_find_root(&prev_pos, root_pos, self.active_half.root()) {
            self.reset();

            self.tree[self.active_half].push(Node::new_root());

            let mut moves = MoveList::new();
            generate_moves(&mut moves, root_pos);

            for &mv in moves.iter() {
                self.tree[self.active_half].push(Node::new(mv, 0.0));
            }

            let active_half = self.active_half;

            let root = self.root_mut();
            root.first_child_idx = NodeIndex::new(active_half, 1);
            root.child_count = moves.len() as u16;

            self.reused_tree = false;
        }

        let policy_ctx = PolicyContext::new(root_pos);
        for child_idx in self.tree[self.active_half][0].children() {
            let mv = self.node(child_idx).mv.unwrap();
            let policy = match root_moves.contains(&mv) {
                true => self.get_policy(policy_ctx.get(root_pos, mv), root_pos, mv, true),
                false => f32::NEG_INFINITY,
            };
            self.node_mut(child_idx).policy = policy;
        }

        let root_child_count = self.root().child_count as usize;
        self.tree[self.active_half][1..root_child_count + 1].sort_by(|a, b| b.policy.partial_cmp(&a.policy).unwrap());

        let unexcluded_end = (1..root_child_count + 1)
            .find(|&child_idx| self.tree[self.active_half][child_idx].is_excluded())
            .unwrap_or(root_child_count + 1);

        let policy_entropy = self.normalize_policy(1..unexcluded_end);
        self.root_mut().set_policy_entropy(policy_entropy);

        self.root_pos = *root_pos;
    }

    fn try_find_root(&mut self, prev_pos: &Position, root_pos: &Position, start: NodeIndex) -> bool {
        if self.tree[self.active_half].is_empty() {
            return false;
        }

        if *root_pos == *prev_pos {
            return true;
        }

        for child_idx in self.tree[self.active_half][start.idx()].children() {
            if child_idx.half() != self.active_half {
                continue;
            }

            let child = self.tree[self.active_half][child_idx.idx()];

            let mut new_pos = *prev_pos;
            new_pos.apply_move(child.mv.unwrap());

            if new_pos == *root_pos {
                if child.child_count == 0 {
                    return false;
                }

                if child.first_child_idx.half() != self.active_half {
                    return false;
                }

                self.copy_root(&child);
                return true;
            }

            if start.is_root() && child.child_count > 0 && self.try_find_root(&new_pos, root_pos, child_idx) {
                return true;
            }
        }

        false
    }

    fn copy_root(&mut self, src: &Node) {
        let src_half = self.active_half;

        for node in self.tree[self.active_half].iter_mut() {
            if node.first_child_idx.half() != self.active_half {
                node.child_count = 0;
            }
        }

        self.active_half = self.active_half.flip();

        self.tree[self.active_half].clear();
        self.tree[self.active_half].push(*src);

        self.tree[self.active_half][0].mv = None;

        let first_child_idx = self.next_free_node_idx();

        for child_idx in src.children() {
            assert_eq!(child_idx.half(), src_half);
            let child = *self.node(child_idx);
            self.tree[self.active_half].push(child);
        }

        self.tree[self.active_half][0].first_child_idx = first_child_idx;
    }

    pub fn flip(&mut self) {
        for node in self.tree[self.active_half].iter_mut() {
            if node.first_child_idx.half() != self.active_half {
                node.child_count = 0;
            }
        }

        let root = *self.root();

        self.active_half = self.active_half.flip();

        self.tree[self.active_half].clear();
        self.tree[self.active_half].push(root);
    }

    #[must_use]
    pub fn active_half(&self) -> TreeHalf {
        self.active_half
    }

    #[must_use]
    pub fn root_idx(&self) -> NodeIndex {
        self.active_half.root()
    }

    #[must_use]
    pub fn root(&self) -> &Node {
        &self.tree[self.active_half][0]
    }

    #[must_use]
    pub fn root_mut(&mut self) -> &mut Node {
        &mut self.tree[self.active_half][0]
    }

    #[must_use]
    pub fn node(&self, idx: NodeIndex) -> &Node {
        &self.tree[idx.half()][idx.idx()]
    }

    #[must_use]
    pub fn node_mut(&mut self, idx: NodeIndex) -> &mut Node {
        &mut self.tree[idx.half()][idx.idx()]
    }

    pub fn expand(&mut self, pos: &Position, node_idx: NodeIndex) -> bool {
        assert!(!self.node(node_idx).is_terminal());
        assert_eq!(self.node(node_idx).child_count, 0);

        let mut moves = MoveList::new();
        generate_moves(&mut moves, pos);

        if self.tree[self.active_half].len() + moves.len() > self.tree[self.active_half].capacity() {
            return false;
        }

        let first_child_idx = self.next_free_node_idx();

        let policy_ctx = PolicyContext::new(pos);
        for (&mv, logit) in moves.iter().zip(policy_ctx.iter_policy(pos, &moves)) {
            let policy = self.get_policy(logit, pos, mv, false);
            self.tree[self.active_half].push(Node::new(mv, policy));
        }

        let policy_entropy = self.normalize_policy(first_child_idx.idx()..self.tree[self.active_half].len());

        let node = self.node_mut(node_idx);

        node.first_child_idx = first_child_idx;
        node.child_count = moves.len() as u16;

        node.set_policy_entropy(policy_entropy);

        true
    }

    #[inline(always)]
    fn get_policy(&self, logit: f32, pos: &Position, mv: Move, root: bool) -> f32 {
        const ROOT_PST: f32 = 3.0;
        const PST: f32 = 2.0;

        if let Some(side) = pos.winner_after(mv) {
            return if side == pos.stm() { 500.0 } else { -500.0 };
        }

        let pst = if root { ROOT_PST } else { PST };

        let net_logit = if self.value_policy {
            let mut new_pos = *pos;
            new_pos.apply_move(mv);
            let value = 1.0 - eval_value_qd(&new_pos).0;
            4.0 * (value / (1.0 - value)).ln() / pst
        } else {
            logit / pst
        };

        let history_logit = self.history.get(pos.stm(), mv) / pst;

        net_logit + history_logit
    }

    pub fn update_history(&mut self, stm: Color, mv: Move, bonus: i32) {
        self.history.update(stm, mv, bonus);
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    fn normalize_policy(&mut self, nodes: Range<usize>) -> f32 {
        let nodes = &mut self.tree[self.active_half][nodes];

        let max = nodes.iter().map(|node| node.policy).reduce(f32::max).unwrap();

        let mut total = 0.0;

        for node in nodes.iter_mut() {
            node.policy = (node.policy - max).exp();
            total += node.policy;
        }

        let mut sum_of_squares = 0.0;

        for node in nodes.iter_mut() {
            node.policy /= total;
            sum_of_squares += node.policy * node.policy;
        }

        (1.0 - sum_of_squares).clamp(0.0, 1.0)
    }

    pub fn copy_children_over(&mut self, node_idx: NodeIndex) -> bool {
        assert_eq!(node_idx.half(), self.active_half);

        let node = self.node(node_idx);
        if node.first_child_idx.half() == self.active_half {
            return true;
        }

        if self.tree[self.active_half].len() + node.child_count as usize > self.tree[self.active_half].capacity() {
            return false;
        }

        let first_child_idx = self.next_free_node_idx();

        for child_idx in node.children() {
            let child = *self.node(child_idx);
            self.tree[self.active_half].push(child);
        }

        self.node_mut(node_idx).first_child_idx = first_child_idx;

        true
    }

    #[must_use]
    pub fn filled_permille(&self) -> usize {
        let capacity = self.tree[self.active_half].capacity();
        let filled = self.tree[self.active_half].len() as f64 / capacity as f64;
        (filled * 1000.0) as usize
    }

    #[must_use]
    pub fn reused_tree(&self) -> bool {
        self.reused_tree
    }

    #[must_use]
    fn next_free_node_idx(&self) -> NodeIndex {
        let idx = self.tree[self.active_half].len() as u64;
        NodeIndex::new(self.active_half, idx)
    }
}

pub fn get_root_moves(
    moves: &mut MoveList,
    root_pos: &Position,
    moves_to_search: &[Move],
    moves_to_exclude: &HashSet<Move>,
) {
    if !moves_to_search.is_empty() {
        print!("info string searchmoves:");
        for &mv in moves_to_search {
            assert!(root_pos.is_legal(mv));
            print!(" {}", mv);
        }
        println!();

        moves.try_extend_from_slice(moves_to_search).unwrap();
    } else {
        generate_moves(moves, root_pos);
    }

    if !moves_to_exclude.is_empty() {
        print!("info string excludemoves:");
        moves.retain(|mv| {
            let keep = !moves_to_exclude.contains(mv);
            if !keep {
                print!(" {}", *mv);
            }
            keep
        });
        println!();
    }
}
