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
        action::{BorrowPcgActionKind, PermissionSemantics},
        edge::{
            abstraction::FunctionCallOrLoop, borrow_flow::BorrowFlowEdgeKind,
            kind::BorrowPcgEdgeKind,
        },
        edge_data::{EdgeData, NodeReplacement},
        graph::BorrowsGraph,
        region_projection::{LifetimeProjectionIdx, LifetimeProjectionLabel},
    },
    coupling::PcgCoupledEdgeKind,
    free_pcs::RepackOp,
    pcg::{CapabilityKind, PcgNode},
    utils::{CompilerCtxt, Place, display::DisplayWithCtxt, maybe_old::MaybeLabelledPlace},
};
use prusti_rustc_interface::middle::mir;
use rustc_hash::{FxHashMap, FxHashSet};
use task_encoder::{EncodeFullError, TaskEncoder};

use super::{
    BodyLabel, ImpureEncVisitor, NodeLp, StmtEffect, local_node,
    steps::{Plan, PlanningCtxt, Step},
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
#[derive(Default)]
pub(super) struct Available<'vir> {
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
#[derive(Default)]
pub(super) struct Held<'vir> {
    available: Available<'vir>,
    consumed: FxHashSet<Resource<'vir>>,
    produced: FxHashSet<Resource<'vir>>,
}

impl<'vir> Held<'vir> {
    /// What is held at the start of a phase, before any of its actions.
    pub(super) fn new(available: Available<'vir>) -> Self {
        Self {
            available,
            consumed: FxHashSet::default(),
            produced: FxHashSet::default(),
        }
    }

    pub(super) fn contains(&self, resource: &Resource<'vir>) -> bool {
        self.produced.contains(resource)
            || (self.available.contains(resource) && !self.consumed.contains(resource))
    }

    pub(super) fn apply(&mut self, effects: &Effects<Resource<'vir>>) {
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

/// Adds to each collapse the places one level below it that the phase holds.
fn collapse_effects<'vir>(
    plans: &[Plan<'_, 'vir>],
    effects: &mut [Effects<Resource<'vir>>],
    available: &Available<'vir>,
) {
    let mut places = available.places.clone();
    for plan_effects in effects.iter() {
        for resource in plan_effects.produces.iter().chain(&plan_effects.consumes) {
            if let Resource::Place(MaybeLabelledPlace::Current(place)) = resource {
                places.insert(*place);
            }
        }
    }
    for (plan, plan_effects) in plans.iter().zip(effects.iter_mut()) {
        for step in &plan.steps {
            let Step::Repack(RepackOp::Collapse(collapse)) = step else {
                continue;
            };
            let to = collapse.to();
            plan_effects.consumes.extend(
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
}

/// The new names of renamed nodes, by their old names (see `PlanningCtxt::renames`).
pub(super) type Renames<'vir> = FxHashMap<NodeLp<'vir>, NodeLp<'vir>>;

/// The nodes that `action` renames.
pub(super) fn renamed_nodes<'a, 'vir>(action: &'a PcgAction<'vir>) -> &'a [NodeReplacement<'vir>] {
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
    /// Plans each of `actions` once, in the PCG's order, and orders the plans
    /// by their effects.
    pub(super) fn plan_phase<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        actions: &[&'a PcgAction<'vir>],
        after: &BorrowsGraph<'vir>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, (Vec<Plan<'a, 'vir>>, Vec<usize>), E> {
        cx.held = Held::new(self.available_at_phase_start());
        // The renames before each action, and the nodes made current.
        let mut renames_before = Vec::with_capacity(actions.len());
        for action in actions {
            renames_before.push(cx.renames.clone());
            cx.record_renames(renamed_nodes(action));
            for (from, to) in renamed_nodes(action).iter().filter_map(renamed_local) {
                if from.label() == Some(LifetimeProjectionLabel::Future) && to.label().is_none() {
                    cx.currents.insert(from, to);
                }
            }
        }
        self.record_holder_unfolds(cx, actions, &renames_before);
        let mut plans = Vec::with_capacity(actions.len());
        let mut effects = Vec::with_capacity(actions.len());
        for (action, renames) in actions.iter().zip(renames_before) {
            cx.renames = renames;
            let plan = self.plan_action(cx, action, after, edge_to_loop)?;
            let plan_effects = self.plan_effects(&plan, &cx.held)?;
            cx.held.apply(&plan_effects);
            plans.push(plan);
            effects.push(plan_effects);
        }
        cx.renames.clear();
        let available = &cx.held.available;
        collapse_effects(&plans, &mut effects, available);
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
        Ok((plans, order))
    }

    /// Fills `PlanningCtxt::holder_unfolds`.
    fn record_holder_unfolds(
        &self,
        cx: &mut PlanningCtxt<'vir>,
        actions: &[&PcgAction<'vir>],
        renames_before: &[Renames<'vir>],
    ) {
        for (action, renames) in actions.iter().zip(renames_before) {
            let PcgAction::Borrow(action) = action else {
                continue;
            };
            let BorrowPcgActionKind::RemoveEdge {
                edge,
                semantics: PermissionSemantics::Return,
            } = action.kind()
            else {
                continue;
            };
            let BorrowPcgEdgeKind::Borrow(borrow) = edge.kind() else {
                continue;
            };
            if !borrow.is_mut() {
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
                let (_, children) = cx
                    .holder_unfolds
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
            BorrowPcgActionKind::RemoveEdge { edge, .. }
            | BorrowPcgActionKind::AddEdge { edge }
            | BorrowPcgActionKind::ReplaceEdge { old: edge, .. } => edge,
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

    pub(super) fn available_at_phase_start(&self) -> Available<'vir> {
        let mut available = Available {
            places: FxHashSet::default(),
            leaves: FxHashSet::default(),
            in_graph: FxHashSet::default(),
            futures: FxHashSet::default(),
            wands: FxHashSet::default(),
            written: None,
        };
        let Some((pcg, label)) = self.phase.start.as_ref() else {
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
        // A node holds its predicates unless an edge passes them on. A
        // borrower's edge into its lender's future node does so only once the
        // future node becomes current, and an outlives edge between unequal
        // regions, e.g. of a shared borrow, never does.
        let passed_on = graph
            .edges()
            .filter(|edge| match edge.kind() {
                BorrowPcgEdgeKind::BorrowFlow(flow) => {
                    !(matches!(
                        flow.kind(),
                        BorrowFlowEdgeKind::BorrowOutlives {
                            regions_equal: false
                        }
                    ) || flow.kind().is_future_from_borrow()
                        && flow.short().label() == Some(LifetimeProjectionLabel::Future))
                }
                _ => true,
            })
            .flat_map(|edge| edge.blocked_nodes(ctxt).collect::<Vec<_>>())
            .filter_map(|node| match node {
                PcgNode::LifetimeProjection(node) => local_node(node),
                PcgNode::Place(_) => None,
            })
            .collect::<FxHashSet<_>>();
        available.leaves = available
            .in_graph
            .iter()
            .copied()
            .filter(|node| !passed_on.contains(node))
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
}

impl<R: PartialEq> Effects<R> {
    /// Appends `next`; what it consumes of what these produce cancels out.
    pub(super) fn then(&mut self, next: Effects<R>) {
        for resource in next.requires {
            if !self.produces.contains(&resource) {
                self.requires.push(resource);
            }
        }
        for resource in next.consumes {
            match self.produces.iter().position(|made| *made == resource) {
                Some(i) => {
                    self.produces.remove(i);
                }
                None => self.consumes.push(resource),
            }
        }
        self.relabels.extend(next.relabels);
        self.produces.extend(next.produces);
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
