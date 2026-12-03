//! The order in which the steps of a PCG phase's actions are encoded.
//!
//! Each step declares the predicates it requires, consumes and produces (its
//! `Effects`). `schedule` orders the steps so that every step comes after the
//! steps that produce what it uses, keeping the PCG's order of their actions
//! wherever the effects allow it.

use std::{cmp::Reverse, collections::BinaryHeap, hash::Hash};

use pcg::{
    action::PcgAction,
    borrow_pcg::{
        action::BorrowPcgActionKind,
        borrow_pcg_edge::BorrowPcgEdge,
        edge::{abstraction::FunctionCallOrLoop, kind::BorrowPcgEdgeKind},
        edge_data::{EdgeData, NodeReplacement},
        graph::BorrowsGraph,
        region_projection::{LifetimeProjectionIdx, LifetimeProjectionLabel},
        state::BorrowsState,
        unblock_graph::BorrowPcgUnblockAction,
    },
    coupling::PcgCoupledEdgeKind,
    free_pcs::RepackOp,
    pcg::{CapabilityKind, PcgNode},
    utils::{
        CompilerCtxt, HasPlace, Place, display::DisplayWithCtxt, maybe_old::MaybeLabelledPlace,
    },
};
use prusti_rustc_interface::middle::mir;
use rustc_hash::{FxHashMap, FxHashSet};
use task_encoder::{EncodeFullError, TaskEncoder};

use super::{
    BodyLabel, Child, EdgeAction, FoldOrUnfold, Footprint, ImpureEncVisitor, NodeLp, StmtEffect,
    local_node,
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

/// Why the steps of a phase cannot be ordered by their effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleError<R> {
    /// The steps, by index, that wait for each other.
    Cycle(Vec<usize>),
    /// Two steps, by index, that can both run consume the same version of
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

/// The order in which to encode the steps with the `effects`, given in the
/// order of their actions in the PCG and of the steps within an action, as
/// indices into `effects`; `available` holds the resources held at the start
/// of the phase, and `exclusive` says whether two steps, by index, never
/// both run, e.g. those valid on different branches: they may consume the
/// same version of a resource.
///
/// A resource may stand for different values within a phase: a node can be
/// renamed away and its name produced again. Each use is therefore bound to
/// one version of its resource, made by a step that can run together with
/// the user:
/// - the newest version produced by an earlier step, if there is one;
/// - otherwise the one held at the start, if the resource is `available`;
/// - otherwise the first version produced by a later step, if there is one:
///   the PCG has an action use what a later one makes, and the order puts
///   the producer first;
/// - otherwise the one held at the start.
///
/// The producer of a version comes before its users, a step that requires a
/// version comes before the one that consumes it, and the steps that require
/// or consume a version come before those that relabel it. Among the steps
/// whose predecessors are encoded, the earliest in the given order comes
/// next, so a step is only ever delayed, and a step without effects keeps
/// its place.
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
        let with_user = |producer: usize| !exclusive(producer, user);
        if let Some(index) = made
            .iter()
            .rposition(|&producer| producer < user && with_user(producer))
        {
            index + 1
        } else if available(resource) {
            0
        } else if let Some(index) = made
            .iter()
            .position(|&producer| producer > user && with_user(producer))
        {
            index + 1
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
    /// The predicates of the result of a `&mut` unsizing coercion as those
    /// of its operand, once the coercion is undone.
    Uncast(Place<'vir>),
}

impl<'vir> Resource<'vir> {
    fn to_short_string(self, ctxt: CompilerCtxt<'_, 'vir>) -> String {
        match self {
            Resource::Place(place) => place.to_short_string(ctxt),
            Resource::Ind(node, p) => format!("{} at {p:?}", node.to_short_string(ctxt)),
            Resource::Wand(block) => format!("the wands of the call in {block:?}"),
            Resource::Uncast(result) => format!("the undone coercion into {result:?}"),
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
    /// their predicates by the phase's actions, or by the phase's folds of
    /// the nodes that no edge involves (see `unproduced_folds`).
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
            Resource::Uncast(_) => false,
        }
    }
}

/// The resources held at a point of the phase in the PCG's order: those
/// available at the start that no action consumed since, and those that an
/// action produced since.
pub(super) struct Held<'a, 'vir> {
    available: &'a Available<'vir>,
    consumed: FxHashSet<Resource<'vir>>,
    produced: FxHashSet<Resource<'vir>>,
}

impl<'vir> Held<'_, 'vir> {
    pub(super) fn contains(&self, resource: &Resource<'vir>) -> bool {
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

/// Adds to each collapse the places one level below it that the phase holds.
fn collapse_effects<'vir>(
    units: &[Unit<'_, 'vir>],
    effects: &mut [Effects<Resource<'vir>>],
    available: &Available<'vir>,
) {
    let mut places = available.places.clone();
    for unit_effects in effects.iter() {
        for resource in unit_effects.produces.iter().chain(&unit_effects.consumes) {
            if let Resource::Place(MaybeLabelledPlace::Current(place)) = resource {
                places.insert(*place);
            }
        }
    }
    for (unit, unit_effects) in units.iter().zip(effects.iter_mut()) {
        let Some(Step::Repack(RepackOp::Collapse(collapse))) = unit.step() else {
            continue;
        };
        let to = collapse.to();
        unit_effects.consumes.extend(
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

/// What the scheduler orders: a step of an action's plan, with the comments
/// before it.
pub(super) struct Unit<'a, 'vir> {
    /// The step and its comments, under the guard of the action's plan.
    plan: Plan<'a, 'vir>,
    /// The index of the action whose plan the step is of; `None` for a step
    /// that the phase needs besides its actions (see `unproduced_folds`).
    action: Option<usize>,
    /// The nodes renamed before the step was planned (see
    /// `PlanningCtxt::renames`).
    renames: Renames<'vir>,
    /// For each block that the guard is only valid if control flow continues
    /// from it to some of its successors, those successors.
    conditions: Vec<(mir::BasicBlock, FxHashSet<mir::BasicBlock>)>,
}

impl<'a, 'vir> Unit<'a, 'vir> {
    /// The step that is not a comment, if there is one.
    fn step(&self) -> Option<&Step<'a, 'vir>> {
        self.plan
            .steps
            .iter()
            .find(|step| !matches!(step, Step::Comment(_)))
    }

    fn step_mut(&mut self) -> Option<&mut Step<'a, 'vir>> {
        self.plan
            .steps
            .iter_mut()
            .find(|step| !matches!(step, Step::Comment(_)))
    }

    /// Whether this unit and `other` never both run: their guards are valid
    /// on different successors of a block.
    fn exclusive(&self, other: &Self) -> bool {
        self.conditions.iter().any(|(from, to_a)| {
            other
                .conditions
                .iter()
                .any(|(other_from, to_b)| from == other_from && to_a.is_disjoint(to_b))
        })
    }
}

/// What two units share if one does what the other would do as well.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Shared<'vir> {
    /// The unfold of a node, by its name at the start of the phase, after
    /// the given number of folds of it in the PCG's order.
    Unfold(NodeLp<'vir>, usize),
    /// The application of the wands of the call in a block.
    Wands(mir::BasicBlock),
}

/// The name at the start of the phase of `node`, named as after `renames`.
/// A node that the phase makes current may be named by its current name
/// before the rename that makes it current (see `PlanningCtxt::borrower_name`).
fn start_name<'vir>(
    renames: &Renames<'vir>,
    currents: &FxHashMap<NodeLp<'vir>, NodeLp<'vir>>,
    node: NodeLp<'vir>,
) -> NodeLp<'vir> {
    let named = |names: &FxHashMap<NodeLp<'vir>, NodeLp<'vir>>| {
        names
            .iter()
            .find_map(|(from, to)| (*to == node).then_some(*from))
    };
    named(renames).or_else(|| named(currents)).unwrap_or(node)
}

/// The name of `node`, a node at the start of the phase, after `renames`.
fn name_after<'vir>(
    renames: &Renames<'vir>,
    currents: &FxHashMap<NodeLp<'vir>, NodeLp<'vir>>,
    node: NodeLp<'vir>,
) -> NodeLp<'vir> {
    renames
        .get(&node)
        .or_else(|| currents.get(&node))
        .copied()
        .unwrap_or(node)
}

/// Merges the units that do the same of the actions that can both run, each
/// into the first of them in the PCG's order: the unfolds of the same
/// version of a node, which unfold it into the parts that all of them unfold
/// it into, and the applications of a call's wands. A fold of the node
/// starts a new version.
fn merge_shared<'a, 'vir>(
    units: Vec<Unit<'a, 'vir>>,
    currents: &FxHashMap<NodeLp<'vir>, NodeLp<'vir>>,
) -> Vec<Unit<'a, 'vir>> {
    let mut folds: FxHashMap<NodeLp<'vir>, usize> = FxHashMap::default();
    let mut merged: Vec<Unit<'a, 'vir>> = Vec::with_capacity(units.len());
    let mut firsts: FxHashMap<Shared<'vir>, Vec<usize>> = FxHashMap::default();
    for unit in units {
        let shared = match unit.step() {
            Some(Step::Node {
                base,
                fold_or_unfold,
                coercion,
                ..
            }) => {
                let node = start_name(&unit.renames, currents, *base);
                let version = folds.entry(node).or_default();
                match fold_or_unfold {
                    FoldOrUnfold::Fold => {
                        *version += 1;
                        None
                    }
                    FoldOrUnfold::Unfold => {
                        coercion.is_none().then_some(Shared::Unfold(node, *version))
                    }
                }
            }
            Some(Step::ApplyWands { block, .. }) => Some(Shared::Wands(*block)),
            _ => None,
        };
        let Some(shared) = shared else {
            merged.push(unit);
            continue;
        };
        let first = firsts
            .get(&shared)
            .into_iter()
            .flatten()
            .copied()
            .find(|&first| !merged[first].exclusive(&unit));
        let Some(first) = first else {
            firsts.entry(shared).or_default().push(merged.len());
            merged.push(unit);
            continue;
        };
        if let Some(Step::Node { children, .. }) = unit.step() {
            let children = children
                .iter()
                .map(|child| Child {
                    node: name_after(
                        &merged[first].renames,
                        currents,
                        start_name(&unit.renames, currents, child.node),
                    ),
                    part: child.part,
                })
                .collect::<Vec<_>>();
            if let Some(Step::Node {
                children: first_children,
                ..
            }) = merged[first].step_mut()
            {
                // A part of the node's place has one predicate per lifetime,
                // which the merged units may name with different labels: a
                // unit after a rename derives the parts from the node's new
                // name, though the rename does not list them.
                for child in children {
                    if !first_children.iter().any(|known| {
                        known.node.base().place() == child.node.base().place()
                            && known.node.region_idx() == child.node.region_idx()
                    }) {
                        first_children.push(child);
                    }
                }
            }
        }
    }
    merged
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
    /// Plans each of `actions` once, in the PCG's order, splits the plans
    /// into their steps, merges the steps that the actions share (see
    /// `merge_shared`), and orders the steps by their effects. `before` are
    /// steps that the phase needs besides its actions, first in the order
    /// unless their effects say otherwise.
    pub(super) fn plan_phase<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        actions: &[&'a PcgAction<'vir>],
        before: Vec<Step<'a, 'vir>>,
        after: &BorrowsGraph<'vir>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, (Vec<Unit<'a, 'vir>>, Vec<usize>), E> {
        let available = self.available(None);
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
        let mut units = Vec::new();
        self.push_units(
            &mut units,
            None,
            Plan::unguarded(before),
            &Renames::default(),
        );
        for (i, (action, renames)) in actions.iter().zip(renames_before).enumerate() {
            cx.renames = renames;
            let plan = self.plan_action(cx, action, after, edge_to_loop)?;
            let renames = cx.renames.clone();
            self.push_units(&mut units, Some(i), plan, &renames);
        }
        cx.renames.clear();
        let units = merge_shared(units, &cx.currents);
        let ctxt = self.pcg_ctxt();
        let order = self.order_units(&units, &available, "a PCG phase", |unit| {
            match unit.action.map(|action| actions[action]) {
                Some(PcgAction::Borrow(action)) => action.kind().to_short_string(ctxt),
                Some(PcgAction::Owned(action)) => format!("{:?}", action.kind()),
                None => "a fold of a node of the assigned place".to_string(),
            }
        })?;
        Ok((units, order))
    }

    /// Plans each of the unblock graph's `actions`, which unblock nodes of
    /// `graph`, merges the steps that they share (see `merge_shared`), and
    /// orders the steps by their effects.
    pub(super) fn plan_unblock<'a>(
        &mut self,
        actions: &'a [BorrowPcgUnblockAction<'vir>],
        graph: &BorrowsGraph<'vir>,
    ) -> EncodeResult<'vir, (Vec<Unit<'a, 'vir>>, Vec<usize>), E> {
        let available = self.available(Some(graph));
        let mut cx = PlanningCtxt::default();
        let mut units = Vec::new();
        for (i, action) in actions.iter().enumerate() {
            let edge_action = match action {
                BorrowPcgUnblockAction::RemoveEdge(_, semantics) => EdgeAction::Remove(*semantics),
                BorrowPcgUnblockAction::AddEdge(..) => EdgeAction::Add,
            };
            let plan = self.plan_edge(&mut cx, action.edge(), edge_action, None, false)?;
            self.push_units(&mut units, Some(i), plan, &cx.renames);
        }
        let units = merge_shared(units, &cx.currents);
        let ctxt = self.pcg_ctxt();
        let order = self.order_units(&units, &available, "an unblocking", |unit| {
            unit.action
                .map(|action| actions[action].edge().kind().to_short_string(ctxt))
                .unwrap_or_default()
        })?;
        Ok((units, order))
    }

    /// The order in which to encode `units`, given in the PCG's order, by
    /// their effects (see `schedule`), with `available` held before them.
    /// An error names the units' actions by `describe`, and their phase or
    /// unblocking by `of`.
    fn order_units(
        &mut self,
        units: &[Unit<'_, 'vir>],
        available: &Available<'vir>,
        of: &str,
        describe: impl Fn(&Unit<'_, 'vir>) -> String,
    ) -> EncodeResult<'vir, Vec<usize>, E> {
        let mut held = Held {
            available,
            consumed: FxHashSet::default(),
            produced: FxHashSet::default(),
        };
        let mut effects = Vec::with_capacity(units.len());
        for unit in units {
            let mut unit_effects = Effects::default();
            for step in &unit.plan.steps {
                let step_effects = self.step_effects(step, &held)?;
                unit_effects.requires.extend(step_effects.requires);
                unit_effects.consumes.extend(step_effects.consumes);
                unit_effects.relabels.extend(step_effects.relabels);
                unit_effects.produces.extend(step_effects.produces);
            }
            held.apply(&unit_effects);
            effects.push(unit_effects);
        }
        collapse_effects(units, &mut effects, available);
        schedule(
            &effects,
            |resource| available.contains(resource),
            |a, b| units[a].exclusive(&units[b]),
        )
        .map_err(|error| {
            let ctxt = self.pcg_ctxt();
            let describe = |i: usize| describe(&units[i]);
            let message = match error {
                ScheduleError::Cycle(waiting) => format!(
                    "the actions of {of} wait for each other: {}",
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
                    "two actions of {of} consume {}: {} and {}",
                    resource.to_short_string(ctxt),
                    describe(first),
                    describe(second)
                ),
            };
            EncodeFullError::internal(message, vec![self.current_span()])
        })
    }

    /// Splits `plan` into units, one per step that is not a comment, with the
    /// comments before it; comments after the last such step go with it.
    fn push_units<'a>(
        &self,
        units: &mut Vec<Unit<'a, 'vir>>,
        action: Option<usize>,
        plan: Plan<'a, 'vir>,
        renames: &Renames<'vir>,
    ) {
        let conditions = plan
            .guard
            .map(|edge| self.branch_choices(edge))
            .unwrap_or_default();
        let first = units.len();
        let mut steps = Vec::new();
        for step in plan.steps {
            let comment = matches!(step, Step::Comment(_));
            steps.push(step);
            if !comment {
                units.push(Unit {
                    plan: Plan {
                        guard: plan.guard,
                        steps: std::mem::take(&mut steps),
                    },
                    action,
                    renames: renames.clone(),
                    conditions: conditions.clone(),
                });
            }
        }
        if steps.is_empty() {
            return;
        }
        match units[first..].last_mut() {
            Some(last) => last.plan.steps.extend(steps),
            None => units.push(Unit {
                plan: Plan {
                    guard: plan.guard,
                    steps,
                },
                action,
                renames: renames.clone(),
                conditions,
            }),
        }
    }

    /// Emits `units` in the `order`; consecutive units of the same action
    /// are emitted under one guard.
    pub(super) fn emit_units(
        &mut self,
        units: Vec<Unit<'_, 'vir>>,
        order: impl IntoIterator<Item = usize>,
        borrows_state: &BorrowsState<'_, 'vir>,
        mut footprint: Option<&mut Footprint<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        let mut units = units.into_iter().map(Some).collect::<Vec<_>>();
        let mut group: Option<(Option<usize>, Plan<'_, 'vir>)> = None;
        for i in order {
            let unit = units[i].take().unwrap();
            if let Some((action, plan)) = &mut group
                && action.is_some()
                && *action == unit.action
            {
                plan.steps.extend(unit.plan.steps);
                continue;
            }
            if let Some((_, plan)) = group.replace((unit.action, unit.plan)) {
                self.emit_plan(&plan, borrows_state, footprint.as_deref_mut())?;
            }
        }
        if let Some((_, plan)) = group {
            self.emit_plan(&plan, borrows_state, footprint)?;
        }
        Ok(())
    }

    /// For each block that `edge` is only valid if control flow continues
    /// from it to some of its successors, those successors.
    fn branch_choices(
        &self,
        edge: &BorrowPcgEdge<'vir>,
    ) -> Vec<(mir::BasicBlock, FxHashSet<mir::BasicBlock>)> {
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

    /// The resources held at the start of the phase (see `Available`), with
    /// the nodes and wands of `graph` instead of the start's if given: the
    /// state that an unblocking in the phase starts from.
    fn available(&self, graph: Option<&BorrowsGraph<'vir>>) -> Available<'vir> {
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
        let graph = graph.unwrap_or(pcg.borrow_pcg().graph());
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
        // future node becomes current.
        let passed_on = graph
            .edges()
            .filter(|edge| match edge.kind() {
                BorrowPcgEdgeKind::BorrowFlow(flow) => {
                    !(flow.kind().is_future_from_borrow()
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
    fn a_consumer_binds_to_a_producer_that_runs_with_it() {
        // The first action runs on another branch than the other two, so
        // the consumer takes what the last action makes on its branch.
        let actions = [
            effects(&[], &[], &["a"]),
            effects(&[], &["a"], &[]),
            effects(&[], &[], &["a"]),
        ];
        assert_eq!(
            schedule(&actions, available(&[]), |a, b| (a == 0) != (b == 0)),
            Ok(vec![0, 2, 1])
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
