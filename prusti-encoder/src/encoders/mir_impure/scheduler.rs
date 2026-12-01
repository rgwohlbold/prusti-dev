//! The order in which the actions of a PCG phase are encoded.
//!
//! Each action declares the predicates it requires, consumes and produces
//! (its `Effects`). `schedule` orders the actions so that every action comes
//! after the actions that produce what it uses, keeping the PCG's order
//! wherever the effects allow it.

use std::{cmp::Reverse, collections::BinaryHeap, hash::Hash};

use pcg::{
    action::PcgAction,
    borrow_pcg::{
        GeneralizedLifetime,
        action::BorrowPcgActionKind,
        borrow_pcg_edge::BorrowPcgEdge,
        edge::{
            abstraction::FunctionCallOrLoop, aggregate::AggregateEdge,
            borrow_flow::BorrowFlowEdgeKind, kind::BorrowPcgEdgeKind,
        },
        edge_data::{EdgeData, NodeReplacement},
        graph::BorrowsGraph,
        region_projection::{
            ExtractRegionsCtxt, LifetimeProjection, LifetimeProjectionIdx, LifetimeProjectionLabel,
        },
    },
    coupling::PcgCoupledEdgeKind,
    free_pcs::RepackOp,
    pcg::{CapabilityKind, PcgNode},
    utils::{
        CompilerCtxt, HasPlace, Place, display::DisplayWithCtxt, maybe_old::MaybeLabelledPlace,
    },
};
use prusti_rustc_interface::{
    index::IndexVec,
    middle::{mir, ty},
};
use rustc_hash::{FxHashMap, FxHashSet};
use task_encoder::{EncodeFullError, TaskEncoder};

use super::{
    BodyLabel, Child, EdgeAction, FoldOrUnfold, ImpureEncVisitor, NodeLp, StmtEffect, local_node,
};
use crate::encoders::{
    mir_shared::{EncodeResult, PureRvalueEnc},
    ty::generics::lifetime_position::LifetimePosition,
};

/// The resources an action uses: those it reads and leaves in place
/// (`requires`), those it takes (`consumes`), those it renames (`relabels`:
/// whatever of them the other actions leave, as a rename takes nothing) and
/// those it makes (`produces`).
#[derive(Clone, Debug)]
pub(crate) struct Effects<R> {
    pub(crate) requires: Vec<R>,
    pub(crate) consumes: Vec<R>,
    pub(crate) relabels: Vec<R>,
    pub(crate) produces: Vec<R>,
}

impl<R> Default for Effects<R> {
    fn default() -> Self {
        Self {
            requires: Vec::new(),
            consumes: Vec::new(),
            relabels: Vec::new(),
            produces: Vec::new(),
        }
    }
}

/// Why the actions of a phase cannot be ordered by their effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleError<R> {
    /// The actions, by index, that wait for each other.
    Cycle(Vec<usize>),
    /// Two actions, by index, that can both run consume the same version of
    /// `resource`.
    DoubleConsume {
        resource: R,
        first: usize,
        second: usize,
    },
}

/// A version of a resource: 0 is the one held before the phase, `k` the one
/// that the `k`-th producer of the resource in the PCG's order makes.
type Version<R> = (R, usize);

/// The order in which to encode the actions with the `effects`, given in the
/// PCG's order, as indices into `effects`; `available` holds the resources
/// held at the start of the phase, and `exclusive` says whether two actions,
/// by index, never both run, e.g. those valid on different branches: they
/// may consume the same version of a resource.
///
/// A resource may stand for different values within a phase: a node can be
/// renamed away and its name produced again. Each use is therefore bound to
/// one version of its resource:
/// - the newest version produced by an earlier action, if there is one;
/// - otherwise the one held at the start, if the resource is `available`;
/// - otherwise the first version produced by a later action, if there is
///   one: the PCG has an action use what a later one makes, and the order
///   puts the producer first;
/// - otherwise the one held at the start.
///
/// The producer of a version comes before its users, an action that requires
/// a version comes before the one that consumes it, and the actions that
/// require or consume a version come before those that relabel it. Among the
/// actions whose predecessors are encoded, the one earliest in the PCG's
/// order comes next, so an action is only ever delayed, and an action
/// without effects keeps its place.
pub(crate) fn schedule<R: Clone + Eq + Hash>(
    effects: &[Effects<R>],
    available: impl Fn(&R) -> bool,
    exclusive: impl Fn(usize, usize) -> bool,
) -> Result<Vec<usize>, ScheduleError<R>> {
    let mut producers: FxHashMap<R, Vec<usize>> = FxHashMap::default();
    for (i, action) in effects.iter().enumerate() {
        for resource in &action.produces {
            producers.entry(resource.clone()).or_default().push(i);
        }
    }
    let bind = |resource: &R, user: usize| -> usize {
        let Some(made) = producers.get(resource) else {
            return 0;
        };
        let earlier = made.iter().take_while(|&&producer| producer < user).count();
        if earlier > 0 || available(resource) {
            earlier
        } else if made.iter().any(|&producer| producer > user) {
            1
        } else {
            0
        }
    };
    let producer_of = |(resource, version): &Version<R>| -> Option<usize> {
        version
            .checked_sub(1)
            .map(|index| producers[resource][index])
    };

    let mut successors: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); effects.len()];
    let mut add_edge = |before: usize, after: usize| {
        if before != after {
            successors[before].insert(after);
        }
    };
    let mut consumers: FxHashMap<Version<R>, Vec<usize>> = FxHashMap::default();
    let mut requirers: FxHashMap<Version<R>, Vec<usize>> = FxHashMap::default();
    let mut relabelers: FxHashMap<Version<R>, Vec<usize>> = FxHashMap::default();
    for (i, action) in effects.iter().enumerate() {
        for resource in &action.requires {
            let version = (resource.clone(), bind(resource, i));
            if let Some(producer) = producer_of(&version) {
                add_edge(producer, i);
            }
            requirers.entry(version).or_default().push(i);
        }
        for resource in &action.consumes {
            let version = (resource.clone(), bind(resource, i));
            if let Some(producer) = producer_of(&version) {
                add_edge(producer, i);
            }
            let earlier = consumers.entry(version).or_default();
            if let Some(&first) = earlier.iter().find(|&&first| !exclusive(first, i)) {
                return Err(ScheduleError::DoubleConsume {
                    resource: resource.clone(),
                    first,
                    second: i,
                });
            }
            earlier.push(i);
        }
        for resource in &action.relabels {
            let version = (resource.clone(), bind(resource, i));
            if let Some(producer) = producer_of(&version) {
                add_edge(producer, i);
            }
            relabelers.entry(version).or_default().push(i);
        }
    }
    for (version, users) in &requirers {
        for &consumer in consumers.get(version).into_iter().flatten() {
            for &user in users {
                add_edge(user, consumer);
            }
        }
    }
    for (version, relabeling) in &relabelers {
        let users = requirers.get(version).into_iter().flatten();
        for &user in users.chain(consumers.get(version).into_iter().flatten()) {
            for &relabeler in relabeling {
                add_edge(user, relabeler);
            }
        }
    }

    let mut waiting_for = vec![0usize; effects.len()];
    for after in successors.iter().flatten() {
        waiting_for[*after] += 1;
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..effects.len())
        .filter(|&i| waiting_for[i] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(effects.len());
    while let Some(Reverse(next)) = ready.pop() {
        order.push(next);
        for &after in &successors[next] {
            waiting_for[after] -= 1;
            if waiting_for[after] == 0 {
                ready.push(Reverse(after));
            }
        }
    }
    if order.len() < effects.len() {
        return Err(ScheduleError::Cycle(
            (0..effects.len()).filter(|&i| waiting_for[i] > 0).collect(),
        ));
    }
    Ok(order)
}

/// A predicate that an action of a phase requires, consumes or produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Resource<'vir> {
    /// The owned predicate of a place, current or an earlier version.
    Place(MaybeLabelledPlace<'vir>),
    /// The indirect predicate of a node at one of its positions.
    Ind(NodeLp<'vir>, LifetimePosition),
    /// The wands that the call in a block inhaled.
    Wand(mir::BasicBlock),
}

impl<'vir> Resource<'vir> {
    fn to_short_string(self, ctxt: CompilerCtxt<'_, 'vir>) -> String {
        match self {
            Resource::Place(place) => place.to_short_string(ctxt),
            Resource::Ind(node, p) => format!("{} at {p:?}", node.to_short_string(ctxt)),
            Resource::Wand(block) => format!("the wands of the call in {block:?}"),
        }
    }
}

/// The resources held at the start of a phase, by the invariant of the PCG
/// state there: every lifetime-projection node that is a leaf and not a
/// future node holds its predicates folded, as does a current node that the
/// graph does not mention, unless its future node is in the graph: it gets
/// them back when that becomes current; every place with capability E, e or
/// R holds its owned predicate; and every call edge in the graph holds the
/// call's wands.
struct Available<'vir> {
    places: FxHashSet<Place<'vir>>,
    leaves: FxHashSet<NodeLp<'vir>>,
    in_graph: FxHashSet<NodeLp<'vir>>,
    /// The places and lifetimes of the future nodes in the graph.
    futures: FxHashSet<(MaybeLabelledPlace<'vir>, LifetimeProjectionIdx)>,
    wands: FxHashSet<mir::BasicBlock>,
    /// The place an assignment wrote right before the phase: its nodes get
    /// their predicates by the phase's actions, or after them (see
    /// `fold_unproduced_nodes`).
    written: Option<Place<'vir>>,
}

impl<'vir> Available<'vir> {
    fn contains(&self, resource: &Resource<'vir>) -> bool {
        match resource {
            Resource::Place(MaybeLabelledPlace::Current(place)) => self.places.contains(place),
            Resource::Place(MaybeLabelledPlace::Labelled(_)) => false,
            Resource::Ind(node, _) => {
                node.label() != Some(LifetimeProjectionLabel::Future)
                    && self
                        .written
                        .is_none_or(|written| node.base() != written.into())
                    && (self.leaves.contains(node)
                        || (node.label().is_none()
                            && !self.in_graph.contains(node)
                            && !self.futures.contains(&(node.base(), node.region_idx()))))
            }
            Resource::Wand(block) => self.wands.contains(block),
        }
    }
}

/// The resources held at a point of the phase in the PCG's order: those
/// available at the start that no action consumed since, and those that an
/// action produced since.
struct Held<'a, 'vir> {
    available: &'a Available<'vir>,
    consumed: FxHashSet<Resource<'vir>>,
    produced: FxHashSet<Resource<'vir>>,
}

impl<'vir> Held<'_, 'vir> {
    fn contains(&self, resource: &Resource<'vir>) -> bool {
        self.produced.contains(resource)
            || (self.available.contains(resource) && !self.consumed.contains(resource))
    }

    fn apply(&mut self, effects: &Effects<Resource<'vir>>) {
        for resource in effects.consumes.iter().chain(&effects.relabels) {
            self.produced.remove(resource);
            self.consumed.insert(*resource);
        }
        for resource in &effects.produces {
            self.consumed.remove(resource);
            self.produced.insert(*resource);
        }
    }
}

/// The new names of renamed nodes, by their old names (see `phase_renames`).
type Renames<'vir> = FxHashMap<NodeLp<'vir>, NodeLp<'vir>>;

/// The nodes that `action` renames.
fn renamed_nodes<'a, 'vir>(action: &'a PcgAction<'vir>) -> &'a [NodeReplacement<'vir>] {
    match action {
        PcgAction::Borrow(action) => match action.kind() {
            BorrowPcgActionKind::LabelPlace(label) => label.renamed_nodes(),
            BorrowPcgActionKind::LabelLifetimeProjection(label) => label.renamed_nodes(),
            BorrowPcgActionKind::Restore(restore) => restore.renamed_nodes(),
            _ => &[],
        },
        PcgAction::Owned(_) => &[],
    }
}

/// The nodes of the lifetime projections that `replacement` renames, if both
/// are of local places.
fn renamed_local<'vir>(
    replacement: &NodeReplacement<'vir>,
) -> Option<(NodeLp<'vir>, NodeLp<'vir>)> {
    match (replacement.from(), replacement.to()) {
        (PcgNode::LifetimeProjection(from), PcgNode::LifetimeProjection(to)) => {
            Some((local_node(from)?, local_node(to)?))
        }
        _ => None,
    }
}

impl<'vir, 'enc, E: TaskEncoder> ImpureEncVisitor<'vir, 'enc, E> {
    /// The order in which to encode the `actions` of the phase, and for each
    /// action the renames of the actions before it in the PCG's order (see
    /// `phase_renames`), which its encoding reads the PCG state at the
    /// start of the phase with.
    pub(super) fn phase_order(
        &mut self,
        actions: &[&PcgAction<'vir>],
        after: &BorrowsGraph<'vir>,
    ) -> EncodeResult<'vir, (Vec<usize>, Vec<Renames<'vir>>), E> {
        let available = self.available_at_phase_start();
        // The renames before each action.
        let mut renames_before = Vec::with_capacity(actions.len());
        self.phase_renames.clear();
        self.phase_currents.clear();
        for action in actions {
            renames_before.push(self.phase_renames.clone());
            self.record_renames(renamed_nodes(action));
            for (from, to) in renamed_nodes(action).iter().filter_map(renamed_local) {
                if from.label() == Some(LifetimeProjectionLabel::Future) && to.label().is_none() {
                    self.phase_currents.insert(from, to);
                }
            }
        }
        self.record_holder_unfolds(actions, &renames_before);
        let mut held = Held {
            available: &available,
            consumed: FxHashSet::default(),
            produced: FxHashSet::default(),
        };
        let mut effects = Vec::with_capacity(actions.len());
        // The first removal of an edge of a call applies the call's wands
        // (see `phase_applied_calls`).
        let mut applied = FxHashSet::default();
        for (i, action) in actions.iter().enumerate() {
            self.phase_renames = renames_before[i].clone();
            let mut action_effects = self.action_effects(action, after, &held)?;
            action_effects.consumes.retain(|resource| match resource {
                Resource::Wand(call) => applied.insert(*call),
                _ => true,
            });
            held.apply(&action_effects);
            effects.push(action_effects);
        }
        self.phase_renames.clear();
        self.collapse_effects(actions, &mut effects, &available);
        let conditions = actions
            .iter()
            .map(|action| self.branch_choices(action))
            .collect::<Vec<_>>();
        let exclusive = |a: usize, b: usize| {
            conditions[a].iter().any(|(from, to_a)| {
                conditions[b]
                    .iter()
                    .any(|(other, to_b)| from == other && to_a.is_disjoint(to_b))
            })
        };
        let order = schedule(&effects, |resource| available.contains(resource), exclusive)
            .map_err(|error| {
                let ctxt = self.pcg_ctxt();
                let describe = |i: usize| match actions[i] {
                    PcgAction::Borrow(action) => action.kind().to_short_string(ctxt),
                    PcgAction::Owned(action) => format!("{:?}", action.kind()),
                };
                let message = match error {
                    ScheduleError::Cycle(waiting) => format!(
                        "the actions of a PCG phase wait for each other: {}",
                        waiting
                            .into_iter()
                            .map(describe)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    ScheduleError::DoubleConsume {
                        resource,
                        first,
                        second,
                    } => format!(
                        "two actions of a PCG phase consume {}: {} and {}",
                        resource.to_short_string(ctxt),
                        describe(first),
                        describe(second)
                    ),
                };
                EncodeFullError::internal(message, vec![self.current_span()])
            })?;
        Ok((order, renames_before))
    }

    /// Records, for each node on the way from a holder to a reference whose
    /// borrow an action of the phase removes, the first such removal and the
    /// parts toward all of them, by their names at the start of the phase
    /// (see `holder_unfolds`).
    fn record_holder_unfolds(
        &mut self,
        actions: &[&PcgAction<'vir>],
        renames_before: &[Renames<'vir>],
    ) {
        self.phase_holder_unfolds.clear();
        for (action, renames) in actions.iter().zip(renames_before) {
            let PcgAction::Borrow(action) = action else {
                continue;
            };
            let BorrowPcgActionKind::RemoveEdge(edge) = action.kind() else {
                continue;
            };
            let BorrowPcgEdgeKind::Borrow(borrow) = edge.kind() else {
                continue;
            };
            if !borrow.is_mut() || self.phase_redirected.contains(edge.kind()) {
                continue;
            }
            let Some(holder) = self.borrow_holder(edge, borrow.holder().is_some()) else {
                continue;
            };
            let start_name = renames
                .iter()
                .find_map(|(from, to)| (*to == holder).then_some(*from))
                .unwrap_or(holder);
            for (node, child) in self.holder_path(start_name, borrow.assigned_ref()) {
                let (_, children) = self
                    .phase_holder_unfolds
                    .entry(node)
                    .or_insert_with(|| (edge.kind().clone(), Vec::new()));
                if !children.iter().any(|known| known.node == child.node) {
                    children.push(child);
                }
            }
        }
    }

    /// For each block that `action`'s edge is only valid if control flow
    /// continues from it to some of its successors, those successors.
    fn branch_choices(
        &self,
        action: &PcgAction<'vir>,
    ) -> Vec<(mir::BasicBlock, FxHashSet<mir::BasicBlock>)> {
        let PcgAction::Borrow(action) = action else {
            return Vec::new();
        };
        let edge = match action.kind() {
            BorrowPcgActionKind::RemoveEdge(edge) | BorrowPcgActionKind::AddEdge { edge } => edge,
            _ => return Vec::new(),
        };
        edge.conditions()
            .all_branch_choices()
            .map(|choices| {
                (
                    choices.from(),
                    choices.successors(self.body).into_iter().collect(),
                )
            })
            .collect()
    }

    fn available_at_phase_start(&self) -> Available<'vir> {
        let mut available = Available {
            places: FxHashSet::default(),
            leaves: FxHashSet::default(),
            in_graph: FxHashSet::default(),
            futures: FxHashSet::default(),
            wands: FxHashSet::default(),
            written: None,
        };
        let Some((pcg, label)) = self.phase_start.as_ref() else {
            return available;
        };
        if let BodyLabel::AfterEffect(location, StmtEffect::Main) = *label
            && let Some(statement) = self.body[location.block]
                .statements
                .get(location.statement_index)
            && let mir::StatementKind::Assign(box (dest, _)) = &statement.kind
        {
            available.written = Some(Place::from(*dest));
        }
        let ctxt = self.pcg_ctxt();
        available.places = [
            CapabilityKind::Exclusive,
            CapabilityKind::ShallowExclusive,
            CapabilityKind::Read,
        ]
        .into_iter()
        .flat_map(|capability| pcg.places_with_capability(capability))
        .collect();
        let graph = pcg.borrow_pcg().graph();
        let lifetime_projection = |node: PcgNode<'vir>| match node {
            PcgNode::LifetimeProjection(node) => local_node(node),
            PcgNode::Place(_) => None,
        };
        available.in_graph = graph
            .frozen_graph()
            .nodes(ctxt)
            .iter()
            .filter_map(|node| lifetime_projection(*node))
            .collect();
        available.futures = available
            .in_graph
            .iter()
            .filter(|node| node.label() == Some(LifetimeProjectionLabel::Future))
            .map(|node| (node.base(), node.region_idx()))
            .collect();
        available.leaves = graph
            .frozen_graph()
            .leaf_nodes(ctxt)
            .into_iter()
            .filter_map(|node| lifetime_projection(node.into()))
            .collect();
        available.wands = graph
            .edges()
            .filter_map(|edge| match edge.kind() {
                BorrowPcgEdgeKind::Coupled(PcgCoupledEdgeKind(
                    FunctionCallOrLoop::FunctionCall(call_edge),
                )) => Some(call_edge.metadata().location().block),
                _ => None,
            })
            .collect();
        available
    }

    /// The node of the place that holds a borrow's reference, if the borrow
    /// of `edge` has a holder.
    fn borrow_holder(&self, edge: &BorrowPcgEdge<'vir>, has_holder: bool) -> Option<NodeLp<'vir>> {
        if !has_holder {
            return None;
        }
        edge.blocked_by_nodes(self.pcg_ctxt())
            .find_map(|node| match node {
                PcgNode::LifetimeProjection(node) => Some(node),
                PcgNode::Place(_) => None,
            })
    }

    /// The effects of `action` as its encoding has them (see
    /// `borrow_action` and `pcg_repack`); `held` holds the resources held
    /// before it in the PCG's order.
    fn action_effects(
        &mut self,
        action: &PcgAction<'vir>,
        after: &BorrowsGraph<'vir>,
        held: &Held<'_, 'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let mut effects = Effects::default();
        let renamed = renamed_nodes(action);
        let action = match action {
            PcgAction::Owned(owned) => return Ok(self.repack_effects(owned.kind())),
            PcgAction::Borrow(action) => action,
        };
        // A rename moves what the old name holds to the new one.
        for (from, to) in renamed.iter().filter_map(renamed_local) {
            if from.label() == Some(LifetimeProjectionLabel::Future) || !self.holds_predicates(from)
            {
                continue;
            }
            let (_, _, positions) = self.node_positions(from)?;
            for p in positions {
                if held.contains(&Resource::Ind(from, p)) {
                    effects.relabels.push(Resource::Ind(from, p));
                    effects.produces.push(Resource::Ind(to, p));
                }
            }
        }
        self.record_renames(renamed);
        // A future node that becomes current is folded from its parts and
        // takes from its borrowers (see `fold_from_parts` and
        // `take_from_borrowers`).
        for (from, to) in renamed.iter().filter_map(renamed_local) {
            if from.label() != Some(LifetimeProjectionLabel::Future) || to.label().is_some() {
                continue;
            }
            let parts = self.expansion_parts_of_future(from, to);
            if !parts.is_empty() {
                effects.extend(self.node_effects(to, &parts, FoldOrUnfold::Fold)?);
            }
            for borrower in self.future_borrowers(from) {
                let borrower = self.borrower_name(borrower);
                let lender = Child {
                    node: to,
                    part: super::Part::Referent,
                };
                let ty = borrower.base().place().ty(self.pcg_ctxt()).ty;
                let not_ref = !matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut));
                if not_ref && self.holder_aggregate(borrower).is_some() {
                    effects.extend(self.hand_back_effects(borrower, lender)?);
                } else if let Some(held) = not_ref
                    .then(|| self.held_reference_effects(borrower, from, lender))
                    .transpose()?
                    .flatten()
                {
                    effects.extend(held);
                } else {
                    effects.extend(self.node_effects(borrower, &[lender], FoldOrUnfold::Unfold)?);
                }
            }
        }
        match action.kind() {
            BorrowPcgActionKind::RemoveEdge(edge)
                if self.phase_redirected.contains(edge.kind()) => {}
            BorrowPcgActionKind::AddEdge { edge }
                if self.phase_replacements.contains(edge.kind()) => {}
            BorrowPcgActionKind::RemoveEdge(edge) => {
                effects.extend(self.edge_effects(edge, EdgeAction::Remove, after)?);
            }
            BorrowPcgActionKind::AddEdge { edge } => {
                effects.extend(self.edge_effects(edge, EdgeAction::Add, after)?);
            }
            BorrowPcgActionKind::Weaken(weaken)
                if matches!(
                    weaken.from_cap(),
                    CapabilityKind::Exclusive | CapabilityKind::ShallowExclusive
                ) && matches!(weaken.to_cap(), None | Some(CapabilityKind::Write))
                    && !weaken.is_for_storage_dead() =>
            {
                effects
                    .consumes
                    .push(Resource::Place(weaken.place().into()));
            }
            _ => {}
        }
        Ok(effects)
    }

    /// The effects of the owned action `repack_op` (see `pcg_repack`). Those
    /// of a collapse are completed by `collapse_effects`.
    fn repack_effects(&self, repack_op: &RepackOp<'vir>) -> Effects<Resource<'vir>> {
        let mut effects = Effects::default();
        match repack_op {
            RepackOp::Expand(expand) if !matches!(expand.capability(), CapabilityKind::Write) => {
                effects.consumes.push(Resource::Place(expand.from().into()));
                effects.produces.extend(
                    expand
                        .target_places(self.pcg_ctxt())
                        .into_iter()
                        .map(|place| Resource::Place(place.into())),
                );
            }
            RepackOp::Collapse(collapse)
                if !matches!(collapse.capability(), CapabilityKind::Write) =>
            {
                effects.produces.push(Resource::Place(collapse.to().into()));
            }
            RepackOp::Weaken(weaken)
                if matches!(
                    weaken.from_cap(),
                    CapabilityKind::Exclusive | CapabilityKind::ShallowExclusive
                ) && weaken.to_cap().is_write()
                    && !weaken.is_for_storage_dead() =>
            {
                effects
                    .consumes
                    .push(Resource::Place(weaken.place().into()));
            }
            _ => {}
        }
        effects
    }

    /// Adds to each collapse of the phase the places it consumes: the
    /// places one level below the place it collapses into that the phase
    /// holds at some point.
    fn collapse_effects(
        &self,
        actions: &[&PcgAction<'vir>],
        effects: &mut [Effects<Resource<'vir>>],
        available: &Available<'vir>,
    ) {
        let mut places = available.places.clone();
        for action_effects in effects.iter() {
            for resource in action_effects
                .produces
                .iter()
                .chain(&action_effects.consumes)
            {
                if let Resource::Place(MaybeLabelledPlace::Current(place)) = resource {
                    places.insert(*place);
                }
            }
        }
        for (action, action_effects) in actions.iter().zip(effects.iter_mut()) {
            let PcgAction::Owned(owned) = action else {
                continue;
            };
            let RepackOp::Collapse(collapse) = owned.kind() else {
                continue;
            };
            if matches!(collapse.capability(), CapabilityKind::Write) {
                continue;
            }
            let to = collapse.to();
            action_effects.consumes.extend(
                places
                    .iter()
                    .filter(|place| {
                        place.local == to.local
                            && place.projection.len() == to.projection.len() + 1
                            && place.projection.starts_with(to.projection)
                    })
                    .map(|place| Resource::Place((*place).into())),
            );
        }
    }

    /// The effects of adding or removing `edge` (see
    /// `pcs_handle_edge_conditionless`).
    fn edge_effects(
        &mut self,
        edge: &BorrowPcgEdge<'vir>,
        edge_action: EdgeAction,
        after: &BorrowsGraph<'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let mut effects = Effects::default();
        match edge.kind() {
            // Removing a borrow unfolds the predicate at the reference's own
            // position, which gives back the lent place.
            BorrowPcgEdgeKind::Borrow(borrow) if borrow.is_mut() && edge_action.is_remove() => {
                let assigned = borrow.assigned_ref();
                let reference = if let Some(holder) =
                    self.borrow_holder(edge, borrow.holder().is_some())
                {
                    let reference = self
                        .holder_path(holder, assigned)
                        .last()
                        .map(|(_, child)| child.node);
                    for (node, children) in self.holder_unfolds(edge.kind(), holder, assigned) {
                        effects.extend(self.node_effects(node, &children, FoldOrUnfold::Unfold)?);
                    }
                    reference
                } else {
                    // A reference moved into an aggregate is unfolded by its
                    // value too (see `pcs_handle_edge_conditionless`), once the
                    // removal of the aggregate edge, if in the phase, gives it
                    // its predicate.
                    self.borrow_holder(edge, true)
                };
                if let Some(reference) = reference {
                    effects.consumes.extend(self.top_level(reference)?);
                }
                effects
                    .produces
                    .push(Resource::Place(borrow.blocked_place()));
            }
            BorrowPcgEdgeKind::Aggregate(aggregate) => {
                let target = aggregate.target();
                if self.aggregate_moves_predicates(target, edge_action) {
                    let mut parts = self.aggregate_operand_nodes(aggregate, target);
                    if edge_action.is_remove() {
                        parts.extend(self.held_reference_parts(target));
                    }
                    effects.extend(self.node_effects(
                        target,
                        &parts,
                        FoldOrUnfold::for_joining_action(edge_action),
                    )?);
                }
            }
            BorrowPcgEdgeKind::BorrowFlow(borrow_flow)
                if matches!(
                    borrow_flow.kind(),
                    BorrowFlowEdgeKind::BorrowOutlives {
                        regions_equal: true
                    }
                ) && edge_action.is_add() =>
            {
                let sources = local_node(borrow_flow.long())
                    .map(|node| Child {
                        node,
                        part: super::Part::Referent,
                    })
                    .into_iter()
                    .collect::<Vec<_>>();
                effects.extend(self.node_effects(
                    borrow_flow.short(),
                    &sources,
                    FoldOrUnfold::Fold,
                )?);
            }
            BorrowPcgEdgeKind::BorrowFlow(borrow_flow)
                if borrow_flow.kind().is_future_from_borrow()
                    && borrow_flow.short().label() != Some(LifetimeProjectionLabel::Future)
                    && edge_action.is_add() =>
            {
                if let Some(borrower) = local_node(borrow_flow.long()) {
                    let borrower = self.borrower_name(borrower);
                    let lender = borrow_flow.short();
                    if super::is_referent(borrower.base().place()) {
                        // The referent's predicates become the lender's.
                        if self.holds_predicates(borrower) {
                            let (_, _, positions) = self.node_positions(borrower)?;
                            for p in positions {
                                effects.consumes.push(Resource::Ind(borrower, p));
                                effects.produces.push(Resource::Ind(lender, p));
                            }
                        }
                    } else {
                        let lent = lender;
                        let lender = Child {
                            node: lender,
                            part: super::Part::Referent,
                        };
                        let ty = borrower.base().place().ty(self.pcg_ctxt()).ty;
                        let held = if matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut)) {
                            None
                        } else {
                            self.held_reference_effects(borrower, lent, lender)?
                        };
                        match held {
                            Some(held) => effects.extend(held),
                            None => effects.extend(self.node_effects(
                                borrower,
                                &[lender],
                                FoldOrUnfold::Unfold,
                            )?),
                        }
                    }
                }
            }
            // Adding a dereference unfolds the reference: a `&mut`'s predicate
            // at its own position, held by the reference's node that the
            // edge blocks, or a box's owned predicate; removing it folds the
            // reference again.
            BorrowPcgEdgeKind::Deref(deref) => {
                let (reference, referent) = (deref.blocked_place(), deref.deref_place());
                let place = reference.place();
                if !(place.is_shared_ref(self.pcg_ctxt())
                    || place.projects_shared_ref(self.pcg_ctxt()))
                {
                    let ty = place.ty(self.pcg_ctxt()).ty;
                    let of_reference = if matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut)) {
                        match edge
                            .blocked_nodes(self.pcg_ctxt())
                            .find_map(|node| match node {
                                PcgNode::LifetimeProjection(node) => local_node(node),
                                PcgNode::Place(_) => None,
                            }) {
                            Some(node) => self.top_level(node)?,
                            None => Vec::new(),
                        }
                    } else {
                        vec![Resource::Place(reference)]
                    };
                    let of_referent = vec![Resource::Place(referent)];
                    let (consumes, produces) = match edge_action {
                        EdgeAction::Add => (of_reference, of_referent),
                        EdgeAction::Remove => (of_referent, of_reference),
                    };
                    effects.consumes.extend(consumes);
                    effects.produces.extend(produces);
                }
            }
            BorrowPcgEdgeKind::BorrowPcgExpansion(expansion) => match expansion.base() {
                PcgNode::LifetimeProjection(base)
                    if self.expansion_moves_predicates(base, edge_action, Some(after)) =>
                {
                    let children = expansion
                        .expansion()
                        .into_iter()
                        .filter_map(|child| match child {
                            PcgNode::LifetimeProjection(child) => Child::of_place(base, child),
                            PcgNode::Place(_) => None,
                        })
                        .collect::<Vec<_>>();
                    effects.extend(self.node_effects(
                        base,
                        &children,
                        FoldOrUnfold::for_action(edge_action),
                    )?);
                }
                PcgNode::Place(base) => {
                    let parts = expansion
                        .expansion()
                        .into_iter()
                        .filter_map(|child| match child {
                            PcgNode::Place(part) => Some(Resource::Place(part)),
                            PcgNode::LifetimeProjection(_) => None,
                        })
                        .collect::<Vec<_>>();
                    let base = vec![Resource::Place(base)];
                    let (consumes, produces) = match edge_action {
                        EdgeAction::Add => (base, parts),
                        EdgeAction::Remove => (parts, base),
                    };
                    effects.consumes.extend(consumes);
                    effects.produces.extend(produces);
                }
                _ => {}
            },
            BorrowPcgEdgeKind::Coupled(PcgCoupledEdgeKind(FunctionCallOrLoop::FunctionCall(
                call_edge,
            ))) if edge_action.is_remove() => {
                let block = call_edge.metadata().location().block;
                if !self.wandless_calls.contains(&block) {
                    effects.consumes.push(Resource::Wand(block));
                }
            }
            _ => {}
        }
        Ok(effects)
    }

    /// The parts of `aggregate`, an aggregate edge into `target`, and the other
    /// nodes of the parts' places: unfolding `target` gives the parts'
    /// places back all their predicates at the positions of `target`'s
    /// lifetime, also those whose edges into `target` the PCG removed, e.g.
    /// when it moved a reference's borrow along with the value.
    fn aggregate_operand_nodes(
        &self,
        aggregate: &AggregateEdge<'vir>,
        target: NodeLp<'vir>,
    ) -> Vec<Child<'vir>> {
        let ctxt = self.pcg_ctxt();
        let mut children = self.aggregate_parts(aggregate, target);
        for part in children.clone() {
            if matches!(part.part, super::Part::Rest) {
                continue;
            }
            let place = part.node.base();
            let lifetimes: IndexVec<_, GeneralizedLifetime<'vir>> =
                ctxt.extract_regions(place.place().ty(ctxt).ty);
            for lifetime in lifetimes {
                if let Some(node) =
                    LifetimeProjection::new(place, lifetime, part.node.label(), ctxt)
                    && !children.iter().any(|child| child.node == node)
                {
                    children.push(Child {
                        node,
                        part: part.part,
                    });
                }
            }
        }
        children
    }

    /// The effects of giving `lender` back what `holder` holds of it through
    /// the reference it holds (see `hand_back_through_held_reference`), if
    /// it holds the reference of the borrow of `lent`'s place.
    fn held_reference_effects(
        &mut self,
        holder: NodeLp<'vir>,
        lent: NodeLp<'vir>,
        lender: Child<'vir>,
    ) -> EncodeResult<'vir, Option<Effects<Resource<'vir>>>, E> {
        let Some(path) = self.path_to_held_reference(holder, lent) else {
            return Ok(None);
        };
        let mut effects = Effects::default();
        let reference = path.last().map(|(_, child)| child.node);
        for (node, child) in path {
            effects.extend(self.node_effects(node, &[child], FoldOrUnfold::Unfold)?);
        }
        if let Some(reference) = reference {
            effects.extend(self.node_effects(reference, &[lender], FoldOrUnfold::Unfold)?);
        }
        effects.cancel_passed_on();
        Ok(Some(effects))
    }

    /// The effects of giving `lender` back what `holder` holds of it through
    /// the parts of its aggregate (see `hand_back_through_parts`).
    fn hand_back_effects(
        &mut self,
        holder: NodeLp<'vir>,
        lender: Child<'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let Some(aggregate) = self.holder_aggregate(holder) else {
            return Ok(Effects::default());
        };
        let parts = self.aggregate_parts(&aggregate, holder);
        let mut effects = Effects::default();
        if !self.aggregate_moves_predicates(holder, EdgeAction::Remove) {
            let operands = self.aggregate_operand_nodes(&aggregate, holder);
            effects.extend(self.node_effects(holder, &operands, FoldOrUnfold::Unfold)?);
        }
        for part in parts {
            let ty = part.node.base().place().ty(self.pcg_ctxt()).ty;
            if matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut)) {
                effects.extend(self.node_effects(part.node, &[lender], FoldOrUnfold::Unfold)?);
            } else {
                effects.extend(self.hand_back_effects(part.node, lender)?);
            }
        }
        Ok(effects)
    }

    /// The effects of folding or unfolding `base` from or toward `children`
    /// (see `fold_or_unfold_node_as`).
    /// A fold of a current node also requires the predicates of the other
    /// nodes of its place at the positions enclosing its own, which its keys
    /// read through. The node of an enum's variant has the enum's
    /// predicates: its edges move them, though their encoding does nothing.
    fn node_effects(
        &mut self,
        base: NodeLp<'vir>,
        children: &[Child<'vir>],
        fold_or_unfold: FoldOrUnfold,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let mut effects = Effects::default();
        if base.label() == Some(LifetimeProjectionLabel::Future) || !self.holds_predicates(base) {
            return Ok(effects);
        }
        let Some(folded) = self.folded_positions(base, children)? else {
            return Ok(effects);
        };
        let of_base = folded
            .positions
            .iter()
            .map(|&p| Resource::Ind(base, p))
            .collect::<Vec<_>>();
        let mut of_children = Vec::new();
        for &child in children {
            if !self.holds_predicates(child.node) {
                continue;
            }
            for q in self.child_positions(&folded, base, child)? {
                of_children.push(Resource::Ind(child.node, q));
            }
        }
        match fold_or_unfold {
            FoldOrUnfold::Unfold => {
                effects.consumes = of_base;
                effects.produces = of_children;
            }
            FoldOrUnfold::Fold => {
                effects.consumes = of_children;
                effects.produces = of_base;
                if base.label().is_none() {
                    effects.requires = self.enclosing_resources(base, &folded)?;
                }
            }
        }
        Ok(effects)
    }

    /// The predicates of the other nodes of `base`'s place at the positions
    /// enclosing those of `folded`.
    fn enclosing_resources(
        &mut self,
        base: NodeLp<'vir>,
        folded: &super::FoldedPositions<'vir>,
    ) -> EncodeResult<'vir, Vec<Resource<'vir>>, E> {
        let enclosing = folded
            .positions
            .iter()
            .flat_map(|&p| folded.nodes.enclosing(p).iter().copied())
            .collect::<FxHashSet<_>>();
        if enclosing.is_empty() {
            return Ok(Vec::new());
        }
        let ctxt = self.pcg_ctxt();
        let lifetimes: IndexVec<_, GeneralizedLifetime<'vir>> = ctxt.extract_regions(folded.ty);
        let mut resources = Vec::new();
        for lifetime in lifetimes {
            let Some(node) = LifetimeProjection::new(base.base(), lifetime, base.label(), ctxt)
            else {
                continue;
            };
            if node == base {
                continue;
            }
            let (_, _, positions) = self.node_positions(node)?;
            resources.extend(
                positions
                    .into_iter()
                    .filter(|p| enclosing.contains(p))
                    .map(|p| Resource::Ind(node, p)),
            );
        }
        Ok(resources)
    }

    /// The predicates of `node` at its positions that no other position of its
    /// place encloses, e.g. a reference's own.
    fn top_level(&mut self, node: NodeLp<'vir>) -> EncodeResult<'vir, Vec<Resource<'vir>>, E> {
        if node.label() == Some(LifetimeProjectionLabel::Future) || !self.holds_predicates(node) {
            return Ok(Vec::new());
        }
        let (_, nodes, positions) = self.node_positions(node)?;
        Ok(positions
            .into_iter()
            .filter(|&p| nodes.enclosing(p).is_empty())
            .map(|p| Resource::Ind(node, p))
            .collect())
    }

    /// Whether `node` has predicates: a node of a place behind a shared
    /// reference has none (see `has_own_predicates`).
    fn holds_predicates(&self, node: NodeLp<'vir>) -> bool {
        let place = node.base().place();
        !(place.is_shared_ref(self.pcg_ctxt()) || place.projects_shared_ref(self.pcg_ctxt()))
    }
}

impl<R: PartialEq> Effects<R> {
    /// Drops what the steps of one action produce and then consume.
    fn cancel_passed_on(&mut self) {
        let produced = std::mem::take(&mut self.produces);
        for resource in produced {
            match self
                .consumes
                .iter()
                .position(|consumed| *consumed == resource)
            {
                Some(i) => {
                    self.consumes.remove(i);
                }
                None => self.produces.push(resource),
            }
        }
    }
}

impl<R> Effects<R> {
    fn extend(&mut self, other: Effects<R>) {
        self.requires.extend(other.requires);
        self.consumes.extend(other.consumes);
        self.relabels.extend(other.relabels);
        self.produces.extend(other.produces);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn effects(
        requires: &[&'static str],
        consumes: &[&'static str],
        produces: &[&'static str],
    ) -> Effects<&'static str> {
        Effects {
            requires: requires.to_vec(),
            consumes: consumes.to_vec(),
            relabels: Vec::new(),
            produces: produces.to_vec(),
        }
    }

    fn available(names: &[&'static str]) -> impl Fn(&&'static str) -> bool {
        let names: FxHashSet<&'static str> = names.iter().copied().collect();
        move |name| names.contains(name)
    }

    #[test]
    fn keeps_the_order_without_dependencies() {
        let actions = [
            effects(&[], &["a"], &["b"]),
            Effects::default(),
            effects(&[], &["c"], &["d"]),
        ];
        assert_eq!(
            schedule(&actions, available(&["a", "c"]), |_, _| false),
            Ok(vec![0, 1, 2])
        );
    }

    #[test]
    fn a_consumer_waits_for_a_later_producer() {
        let actions = [effects(&[], &["a"], &[]), effects(&[], &[], &["a"])];
        assert_eq!(
            schedule(&actions, available(&[]), |_, _| false),
            Ok(vec![1, 0])
        );
    }

    #[test]
    fn an_available_resource_binds_to_the_start() {
        // The first consumer takes the resource held at the start; the
        // second the one the middle action makes again.
        let actions = [
            effects(&[], &["a"], &[]),
            effects(&[], &[], &["a"]),
            effects(&[], &["a"], &[]),
        ];
        assert_eq!(
            schedule(&actions, available(&["a"]), |_, _| false),
            Ok(vec![0, 1, 2])
        );
    }

    #[test]
    fn a_name_renamed_away_and_back_is_a_new_version() {
        // `x` is renamed to `y` and back; the last consumer takes the `x`
        // that the second rename makes, not the one held at the start.
        let actions = [
            effects(&[], &["x"], &["y"]),
            effects(&[], &["y"], &["x"]),
            effects(&[], &["x"], &[]),
        ];
        assert_eq!(
            schedule(&actions, available(&["x"]), |_, _| false),
            Ok(vec![0, 1, 2])
        );
    }

    #[test]
    fn a_requirer_comes_before_the_consumer() {
        let actions = [effects(&[], &["a"], &[]), effects(&["a"], &[], &[])];
        assert_eq!(
            schedule(&actions, available(&["a"]), |_, _| false),
            Ok(vec![1, 0])
        );
    }

    #[test]
    fn a_take_waits_for_the_removal_that_unfolds_its_borrower() {
        // The PCG makes `n1` current (taking the inner part of `n2`) before
        // it removes the aggregate edge into `n2`, which unfolds `n2` and
        // makes that part; the rename of `n1` follows its take.
        let actions = [
            effects(&[], &["n2.inner"], &["n1"]),
            effects(&[], &["n1"], &["n1 before"]),
            effects(&[], &["n2"], &["n2.inner", "_4"]),
        ];
        assert_eq!(
            schedule(&actions, available(&["n2"]), |_, _| false),
            Ok(vec![2, 0, 1])
        );
    }

    #[test]
    fn a_relabel_comes_after_the_consumer() {
        // The rename of `a` to `b` takes what the later take leaves of `a`.
        let relabel = Effects {
            relabels: vec!["a"],
            produces: vec!["b"],
            ..Effects::default()
        };
        let actions = [relabel, effects(&[], &["a"], &["c"])];
        assert_eq!(
            schedule(&actions, available(&["a"]), |_, _| false),
            Ok(vec![1, 0])
        );
    }

    #[test]
    fn two_consumers_of_one_version_are_an_error() {
        let actions = [effects(&[], &["a"], &[]), effects(&[], &["a"], &[])];
        assert_eq!(
            schedule(&actions, available(&["a"]), |_, _| false),
            Err(ScheduleError::DoubleConsume {
                resource: "a",
                first: 0,
                second: 1,
            })
        );
    }

    #[test]
    fn exclusive_actions_consume_one_version() {
        let actions = [effects(&[], &["a"], &[]), effects(&[], &["a"], &[])];
        assert_eq!(
            schedule(&actions, available(&["a"]), |_, _| true),
            Ok(vec![0, 1])
        );
    }

    #[test]
    fn actions_waiting_for_each_other_are_a_cycle() {
        let actions = [effects(&[], &["a"], &["b"]), effects(&[], &["b"], &["a"])];
        assert_eq!(
            schedule(&actions, available(&[]), |_, _| false),
            Err(ScheduleError::Cycle(vec![0, 1]))
        );
    }
}
