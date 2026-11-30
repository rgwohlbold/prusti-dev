//! The planner: encodes the operations on indirect predicates at a PCG point
//! (a phase of a statement, or a control-flow edge) from the PCG's graphs
//! before and after the point, instead of from the point's actions (see
//! `planner_enabled`).
//!
//! The predicates held are those of the leaves of the graph: the nodes with
//! own predicates that are not future nodes and that no active edge blocks,
//! and the current nodes of places with a capability that are on no edge. A
//! future edge is active once the node it points to is not a future node.
//! The planner
//! 1. applies the renames of the point's labels and restores,
//! 2. compares the active edges before and after the point,
//! 3. removes the edges that the graph after the point lacks, each once the
//!    nodes blocking through it are held; a node it blocked gets its
//!    predicates back once no other edge blocks it,
//! 4. adds the edges that the graph before the point lacks, each once the
//!    nodes it blocks are held, which gives the nodes blocking through it
//!    their predicates,
//! 5. records where the predicates held differ from the leaves after the
//!    point.
//!
//! A node that several edges of a step take is taken by the last of them;
//! an edge into places (e.g. a deref) takes what is held of the nodes it
//! blocks after the other edges of its step. After a statement's effect,
//! the effect gives the new nodes that no edge produces their predicates.
//!
//! The planner emits the operations on predicates for the edges between
//! lifetime projections. The edges that involve places or wands are encoded
//! as the PCG's actions are (see `pcs_handle_edge`), in the planner's order.

use super::*;

/// An edge as the planner sees it.
struct PlanEdge<'vir> {
    edge: BorrowPcgEdge<'vir>,
    /// The edge's kind and the names of its nodes, which identify it across
    /// the point; the names of the graph before the point are renamed.
    key: (String, Vec<String>, Vec<String>),
    /// The nodes of each side whose predicates the planner follows, by name
    /// (renamed as in `key`).
    blocked: Vec<String>,
    blocking: Vec<String>,
    /// Whether the edge is encoded as the PCG's action on it is: one that
    /// involves places or wands.
    by_action: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Remove,
    Add,
}

/// The planner's decision to remove or add an edge, with the nodes that get
/// their predicates from it.
struct Decision {
    step: Step,
    edge: usize,
    /// The nodes whose predicates the edge takes.
    used: Vec<String>,
    made: Vec<String>,
}

/// The predicates held during the planning of a point.
struct Held<'a> {
    held: FxHashSet<String>,
    /// The implicit leaves before the point (current nodes of places with a
    /// capability that are on no edge), by their names before the renames.
    implicit: FxHashSet<String>,
    used_implicit: FxHashSet<String>,
    renames: &'a FxHashMap<String, String>,
    /// The names before the renames of each renamed node.
    origins: &'a FxHashMap<String, Vec<String>>,
}

impl Held<'_> {
    fn has(&self, name: &str) -> bool {
        if self.held.contains(name) {
            return true;
        }
        let unused = |n: &String| self.implicit.contains(n) && !self.used_implicit.contains(n);
        match self.origins.get(name) {
            Some(origins) => origins.iter().any(unused),
            None => !self.renames.contains_key(name) && unused(&name.to_string()),
        }
    }

    fn take(&mut self, name: &str) {
        if self.held.remove(name) {
            return;
        }
        match self.origins.get(name) {
            Some(origins) => self.used_implicit.extend(origins.iter().cloned()),
            None => {
                self.used_implicit.insert(name.to_string());
            }
        }
    }
}

impl Step {
    fn inputs<'e>(self, edge: &'e PlanEdge<'_>) -> &'e [String] {
        match self {
            Step::Remove => &edge.blocking,
            Step::Add => &edge.blocked,
        }
    }

    fn outputs<'e>(self, edge: &'e PlanEdge<'_>) -> &'e [String] {
        match self {
            Step::Remove => &edge.blocked,
            Step::Add => &edge.blocking,
        }
    }

    fn action(self) -> EdgeAction {
        match self {
            Step::Remove => EdgeAction::Remove,
            Step::Add => EdgeAction::Add,
        }
    }
}

/// Decides the edges of `todo` in a step: repeatedly the first edge, in
/// the order of `todo`, whose inputs are held (and, unless `force`, whose
/// `waits` are decided); with `force` also the edges without outputs, which
/// take what is held of their inputs. Leaves the undecided ones in `todo`.
impl Planning<'_, '_> {
    fn step(
        &self,
        todo: &mut Vec<usize>,
        step: Step,
        held: &mut Held<'_>,
        waits: &FxHashMap<usize, Vec<usize>>,
        decisions: &mut Vec<Decision>,
        force: bool,
    ) {
        let edges = self.edges;
        let blocked_after = self.blocked_after;
        let decided = |decisions: &Vec<Decision>, j: usize| {
            decisions.iter().any(|d| d.step == step && d.edge == j)
        };
        loop {
            let next = todo.iter().position(|&i| {
                let edge = &edges[i];
                if step.outputs(edge).is_empty() {
                    return force;
                }
                (force
                    || waits
                        .get(&i)
                        .is_none_or(|js| js.iter().all(|&j| decided(decisions, j))))
                    && step.inputs(edge).iter().all(|n| held.has(n))
            });
            let Some(position) = next else {
                return;
            };
            let i = todo.remove(position);
            let edge = &edges[i];
            let rest = todo
                .iter()
                .flat_map(|&j| step.inputs(&edges[j]).iter())
                .collect::<FxHashSet<_>>();
            let mut used = step
                .inputs(edge)
                .iter()
                .filter(|n| held.has(n) && !rest.contains(n))
                .cloned()
                .collect::<Vec<_>>();
            let mut made = step.outputs(edge).to_vec();
            if step == Step::Remove {
                // A node gets its predicates back from the last edge blocking it;
                // an edge whose nodes stay blocked (e.g. moved to a future node)
                // gives nothing back and takes nothing.
                let still = todo
                    .iter()
                    .flat_map(|&j| edges[j].blocked.iter())
                    .chain(blocked_after.iter())
                    .collect::<FxHashSet<_>>();
                made.retain(|n| !still.contains(n));
                if made.is_empty() && !step.outputs(edge).is_empty() {
                    used.clear();
                }
            }
            for n in &used {
                held.take(n);
            }
            held.held.extend(made.iter().cloned());
            decisions.push(Decision {
                step,
                edge: i,
                used,
                made,
            });
        }
    }
}

/// The edges of a point and the nodes the graph after it blocks, which a
/// step of the planner decides on.
struct Planning<'a, 'vir> {
    edges: &'a [PlanEdge<'vir>],
    blocked_after: &'a FxHashSet<String>,
}

impl<'vir, 'enc, E: TaskEncoder> ImpureEncVisitor<'vir, 'enc, E> {
    /// Encodes the point between the PCG states `before` and `after` with
    /// the point's `actions`, as the planner (see the module). `pcg` is the
    /// state the PCG's actions are encoded with (see `pcg_actions`).
    pub(super) fn planned_actions(
        &mut self,
        pcg: &Pcg<'_, 'vir>,
        actions: &[&PcgAction<'vir>],
        edge_to_loop: bool,
        before: &Pcg<'_, 'vir>,
        after: &BorrowsGraph<'vir>,
        after_effect: bool,
    ) -> EncodeResult<'vir, (), E> {
        let ctxt = self.pcg_ctxt();
        let name = |node: PcgNode<'vir>| node.display_string(ctxt);
        // 1. The renames of the point, chained, by name; the nodes, by name.
        let mut renames: FxHashMap<String, String> = FxHashMap::default();
        let mut nodes: FxHashMap<String, NodeLp<'vir>> = FxHashMap::default();
        for action in actions {
            let PcgAction::Borrow(action) = action else {
                continue;
            };
            let renamed = match action.kind() {
                BorrowPcgActionKind::LabelPlace(label) => label.renamed_nodes(),
                BorrowPcgActionKind::LabelLifetimeProjection(label) => label.renamed_nodes(),
                BorrowPcgActionKind::Restore(restore) => restore.renamed_nodes(),
                _ => &[],
            };
            for replacement in renamed {
                let (from, to) = (name(replacement.from()), name(replacement.to()));
                if let PcgNode::LifetimeProjection(rp) = replacement.from()
                    && let Some(node) = local_node(rp)
                {
                    nodes.entry(from.clone()).or_insert(node);
                }
                for target in renames.values_mut() {
                    if *target == from {
                        *target = to.clone();
                    }
                }
                renames.entry(from).or_insert(to);
            }
        }
        let mut origins: FxHashMap<String, Vec<String>> = FxHashMap::default();
        for (from, to) in &renames {
            origins.entry(to.clone()).or_default().push(from.clone());
        }
        let renamed = |n: String| renames.get(&n).cloned().unwrap_or(n);

        // 2. The active edges of each graph.
        let edges_before = before
            .borrow_pcg()
            .graph()
            .edges()
            .map(|edge| edge.to_owned_edge())
            .collect::<Vec<_>>();
        let edges_after = after
            .edges()
            .map(|edge| edge.to_owned_edge())
            .collect::<Vec<_>>();
        let mut names_before = FxHashSet::default();
        let mut nodes_before = Vec::new();
        for edge in &edges_before {
            for node in edge.blocked_nodes(ctxt) {
                names_before.insert(name(node));
                if let PcgNode::LifetimeProjection(rp) = node
                    && let Some(node) = local_node(rp)
                {
                    nodes
                        .entry(name(PcgNode::LifetimeProjection(rp)))
                        .or_insert(node);
                    nodes_before.push(node);
                }
            }
            for node in edge.blocked_by_nodes(ctxt) {
                let node: PcgNode<'vir> = node.into();
                names_before.insert(name(node));
                if let PcgNode::LifetimeProjection(rp) = node
                    && let Some(node) = local_node(rp)
                {
                    nodes
                        .entry(name(PcgNode::LifetimeProjection(rp)))
                        .or_insert(node);
                    nodes_before.push(node);
                }
            }
        }
        let inactive = |edges: &[BorrowPcgEdge<'vir>]| {
            let kinds = edges
                .iter()
                .map(|edge| self.ipir_edge_kind(edge.kind()))
                .collect::<Vec<_>>();
            // The nodes that future edges other than to a node's own future
            // version point to.
            let fed = edges
                .iter()
                .zip(&kinds)
                .filter(|(_, kind)| {
                    kind.starts_with("flow future") && !kind.ends_with("ToFutureSelf")
                })
                .flat_map(|(edge, _)| edge.blocked_by_nodes(ctxt))
                .map(|node| name(node.into()))
                .collect::<FxHashSet<_>>();
            edges
                .iter()
                .zip(&kinds)
                .map(|(edge, kind)| {
                    let blocking = edge
                        .blocked_by_nodes(ctxt)
                        .map(|node| name(node.into()))
                        .collect::<Vec<_>>();
                    kind.starts_with("flow future")
                        && (blocking.iter().all(|n| n.ends_with(" FUTURE"))
                            || (kind.ends_with("ToFutureSelf")
                                && blocking.iter().any(|n| fed.contains(n))))
                })
                .collect::<Vec<_>>()
        };
        let inactive_before = inactive(&edges_before);
        let inactive_after = inactive(&edges_after);
        let plan_edge = |edge: &BorrowPcgEdge<'vir>, rename: bool| {
            let rename = |n: String| if rename { renamed(n) } else { n };
            let sides = |nodes: Vec<PcgNode<'vir>>| {
                let mut names = nodes.iter().map(|&n| rename(name(n))).collect::<Vec<_>>();
                names.sort();
                let preds = nodes
                    .into_iter()
                    .filter_map(|n| match n {
                        PcgNode::LifetimeProjection(rp) => local_node(rp),
                        PcgNode::Place(_) => None,
                    })
                    .filter(|&n| self.is_planned_node(n))
                    .map(|n| rename(name(PcgNode::LifetimeProjection(n.into()))))
                    .collect::<Vec<_>>();
                (names, preds)
            };
            let (blocked_names, blocked) = sides(edge.blocked_nodes(ctxt).collect());
            let (blocking_names, blocking) =
                sides(edge.blocked_by_nodes(ctxt).map(|n| n.into()).collect());
            PlanEdge {
                edge: edge.clone(),
                key: (
                    self.ipir_edge_kind(edge.kind()),
                    blocked_names,
                    blocking_names,
                ),
                blocked,
                blocking,
                by_action: Self::planned_by_action(edge),
            }
        };
        let plan_before = edges_before
            .iter()
            .zip(&inactive_before)
            .filter(|(_, inactive)| !**inactive)
            .map(|(edge, _)| plan_edge(edge, true))
            .collect::<Vec<_>>();
        let plan_after = edges_after
            .iter()
            .zip(&inactive_after)
            .filter(|(_, inactive)| !**inactive)
            .map(|(edge, _)| plan_edge(edge, false))
            .collect::<Vec<_>>();
        for edge in &edges_after {
            for node in edge.blocked_nodes(ctxt) {
                if let PcgNode::LifetimeProjection(rp) = node
                    && let Some(node) = local_node(rp)
                {
                    nodes
                        .entry(name(PcgNode::LifetimeProjection(rp)))
                        .or_insert(node);
                }
            }
            for node in edge.blocked_by_nodes(ctxt) {
                let node: PcgNode<'vir> = node.into();
                if let PcgNode::LifetimeProjection(rp) = node
                    && let Some(node) = local_node(rp)
                {
                    nodes
                        .entry(name(PcgNode::LifetimeProjection(rp)))
                        .or_insert(node);
                }
            }
        }
        let keys_before = plan_before
            .iter()
            .map(|e| e.key.clone())
            .collect::<FxHashSet<_>>();
        let keys_after = plan_after
            .iter()
            .map(|e| e.key.clone())
            .collect::<FxHashSet<_>>();
        let blocked_in = |plan: &[PlanEdge<'vir>]| {
            plan.iter()
                .flat_map(|e| e.blocked.iter().cloned())
                .collect::<FxHashSet<_>>()
        };
        let leaves_in = |plan: &[PlanEdge<'vir>]| {
            let blocked = blocked_in(plan);
            plan.iter()
                .flat_map(|e| e.blocked.iter().chain(&e.blocking).cloned())
                .filter(|n| !blocked.contains(n))
                .collect::<FxHashSet<_>>()
        };
        let held_start = leaves_in(&plan_before);
        let leaves_after = leaves_in(&plan_after);
        let blocked_after = blocked_in(&plan_after);
        let mut edges = Vec::new();
        let mut removed = Vec::new();
        let mut added = Vec::new();
        for edge in plan_before {
            if !keys_after.contains(&edge.key) {
                removed.push(edges.len());
                edges.push(edge);
            }
        }
        for edge in plan_after {
            if !keys_before.contains(&edge.key) {
                added.push(edges.len());
                edges.push(edge);
            }
        }
        // The implicit leaves before the point.
        let places = [
            CapabilityKind::Exclusive,
            CapabilityKind::Read,
            CapabilityKind::ShallowExclusive,
        ]
        .into_iter()
        .flat_map(|c| before.places_with_capability(c))
        .collect::<FxHashSet<_>>();
        // Whether the lifetime of `node` lives on in a place inside the
        // node's (e.g. a dereferenced reference's).
        let lives_on_inside = |node: &NodeLp<'vir>| {
            nodes_before.iter().any(|inner| {
                inner.region_idx() == node.region_idx()
                    && is_inside(inner.base().place(), node.base().place())
            })
        };
        let implicit = nodes
            .iter()
            .filter(|(n, node)| {
                node.label().is_none()
                    && node.base().is_current()
                    && !names_before.contains(*n)
                    && places.contains(&node.base().place())
                    && self.is_planned_node(**node)
                    && !lives_on_inside(node)
            })
            .map(|(n, _)| n.clone())
            .collect();
        let mut held = Held {
            held: held_start,
            implicit,
            used_implicit: FxHashSet::default(),
            renames: &renames,
            origins: &origins,
        };

        // 3. Remove, and 4. add, the edges.
        let planning = Planning {
            edges: &edges,
            blocked_after: &blocked_after,
        };
        let mut decisions = Vec::new();
        let no_waits = FxHashMap::default();
        let mut todo = removed.clone();
        for force in [false, true] {
            planning.step(
                &mut todo,
                Step::Remove,
                &mut held,
                &no_waits,
                &mut decisions,
                force,
            );
        }
        let stuck_removed = todo;
        // An edge added into a node comes after the edges into the nodes of
        // the same place at the positions enclosing it (see `fold_order`).
        let targets = added
            .iter()
            .map(|&i| {
                edges[i]
                    .edge
                    .blocked_by_nodes(ctxt)
                    .filter_map(|node| match node {
                        PcgNode::LifetimeProjection(node) => Some(node),
                        PcgNode::Place(_) => None,
                    })
                    .filter(|&node| node.label().is_none() && self.has_own_predicates(node))
                    .collect()
            })
            .collect();
        let waits = self
            .enclosed_by(targets)?
            .into_iter()
            .enumerate()
            .map(|(k, js)| (added[k], js.into_iter().map(|j| added[j]).collect()))
            .collect::<FxHashMap<_, Vec<_>>>();
        let mut todo = added.clone();
        for force in [false, true] {
            planning.step(
                &mut todo,
                Step::Add,
                &mut held,
                &waits,
                &mut decisions,
                force,
            );
        }
        if after_effect && !todo.is_empty() {
            // The effect gives the new nodes that no edge produces their
            // predicates.
            let produced = added
                .iter()
                .flat_map(|&i| edges[i].blocking.iter())
                .cloned()
                .collect::<FxHashSet<_>>();
            let new = todo
                .iter()
                .flat_map(|&i| edges[i].blocked.iter())
                .filter(|n| {
                    !held.has(n)
                        && !names_before.contains(*n)
                        && !produced.contains(*n)
                        && !origins.contains_key(*n)
                })
                .cloned()
                .collect::<Vec<_>>();
            held.held.extend(new);
            for force in [false, true] {
                planning.step(
                    &mut todo,
                    Step::Add,
                    &mut held,
                    &waits,
                    &mut decisions,
                    force,
                );
            }
        }
        let stuck_added = todo;

        // 5. Where the predicates held differ from the leaves after the point.
        let places_after = [
            CapabilityKind::Exclusive,
            CapabilityKind::Read,
            CapabilityKind::ShallowExclusive,
        ]
        .into_iter()
        .flat_map(|c| pcg.places_with_capability(c))
        .collect::<FxHashSet<_>>();
        let mut missing = leaves_after
            .iter()
            .filter(|n| !held.has(n))
            // A current node of a place without a readable capability gets
            // its predicates from the write that follows.
            .filter(|n| {
                nodes.get(*n).is_none_or(|node| {
                    node.label().is_some()
                        || !node.base().is_current()
                        || places_after.contains(&node.base().place())
                })
            })
            .cloned()
            .collect::<Vec<_>>();
        missing.sort();
        let mut blocked = held
            .held
            .iter()
            .filter(|n| blocked_after.contains(*n))
            .cloned()
            .collect::<Vec<_>>();
        blocked.sort();
        let stuck = stuck_removed
            .iter()
            .map(|&i| format!("remove {}", edges[i].key.0))
            .chain(
                stuck_added
                    .iter()
                    .map(|&i| format!("add {}", edges[i].key.0)),
            )
            .collect::<Vec<_>>();
        let summary = format!(
            "(planner) removes {} edges, adds {}; leaves not held: [{}]; held but blocked: [{}]; stuck: [{}]",
            removed.len() - stuck_removed.len(),
            added.len() - stuck_added.len(),
            missing.join(", "),
            blocked.join(", "),
            stuck.join(", "),
        );
        comment!(self, "{summary}");
        self.ipir_event(IpirOp::Note(summary));

        // The operations: the removals, the point's other actions, the
        // additions; the stuck edges into or out of places and wands are
        // encoded as their actions are, after the others of their step.
        let decided_removals = decisions.iter().filter(|d| d.step == Step::Remove);
        for decision in decided_removals {
            self.emit_planned(pcg, &edges, decision, &decisions, &renames, edge_to_loop)?;
        }
        for &i in &stuck_removed {
            if edges[i].by_action {
                self.emit_by_action(pcg, &edges[i], Step::Remove, edge_to_loop)?;
            }
        }
        for action in actions {
            match action {
                PcgAction::Borrow(action) => match action.kind() {
                    BorrowPcgActionKind::AddEdge { .. } | BorrowPcgActionKind::RemoveEdge(_) => {}
                    _ => self.borrow_action(pcg, action, edge_to_loop, true)?,
                },
                PcgAction::Owned(action) => self.pcg_repack(action.kind())?,
            }
        }
        let decided_additions = decisions.iter().filter(|d| d.step == Step::Add);
        for decision in decided_additions {
            self.emit_planned(pcg, &edges, decision, &decisions, &renames, edge_to_loop)?;
        }
        for &i in &stuck_added {
            if edges[i].by_action {
                self.emit_by_action(pcg, &edges[i], Step::Add, edge_to_loop)?;
            }
        }
        Ok(())
    }

    /// Emits an edge that involves places or wands: a deref, or the expiry
    /// of a mutable borrow, folds or unfolds the predicate of the reference's
    /// own lifetime (see `planned_reference`); any other such edge is encoded
    /// as the PCG's action on it is (see `pcs_handle_edge`).
    fn emit_by_action(
        &mut self,
        pcg: &Pcg<'_, 'vir>,
        edge: &PlanEdge<'vir>,
        step: Step,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, (), E> {
        let ctxt = self.pcg_ctxt();
        let reference = match edge.edge.kind() {
            BorrowPcgEdgeKind::Deref(deref) => {
                let own = edge.edge.blocked_nodes(ctxt).find_map(|node| match node {
                    PcgNode::LifetimeProjection(rp) => local_node(rp),
                    PcgNode::Place(_) => None,
                });
                Some((
                    deref.blocked_place(),
                    own,
                    FoldOrUnfold::for_action(step.action()),
                ))
            }
            // A reference moved into an aggregate is unfolded by its value
            // (see the borrow's action).
            BorrowPcgEdgeKind::Borrow(borrow)
                if borrow.is_mut()
                    && step == Step::Remove
                    && !(matches!(borrow.assigned_ref(), MaybeLabelledPlace::Labelled(_))
                        && self.phase_start.as_ref().is_some_and(|(pcg, _)| {
                            aggregated_into(pcg.borrow_pcg().graph(), borrow.assigned_ref())
                                .is_some()
                        })) =>
            {
                let own = edge
                    .edge
                    .blocked_by_nodes(ctxt)
                    .find_map(|node| match node {
                        PcgNode::LifetimeProjection(node) => Some(node),
                        PcgNode::Place(_) => None,
                    });
                Some((borrow.assigned_ref(), own, FoldOrUnfold::Unfold))
            }
            _ => None,
        };
        let Some((place, own, fold_or_unfold)) = reference else {
            let mut to_skip = Vec::new();
            return self.pcs_handle_edge(
                pcg.borrow_pcg(),
                &edge.edge,
                step.action(),
                edge_to_loop,
                &mut to_skip,
                None,
            );
        };
        let cond = self.edge_condition(&edge.edge);
        let stmts = self.block(|this| this.planned_reference(place, own, fold_or_unfold))?;
        comment!(
            self,
            "(planner) {} {}",
            match step {
                Step::Remove => "removed",
                Step::Add => "added",
            },
            edge.edge.to_short_string(ctxt)
        );
        self.emit_under_condition(&cond, stmts);
        Ok(())
    }

    /// Folds or unfolds the reference place `place`: for a `&mut`, the
    /// predicate of the reference's own lifetime, which holds the referent
    /// (see `TyUseImpureMutRef`), as the predicate of the node `own` of the
    /// graph, with the keys `fold_or_unfold` (the place's) reads.
    fn planned_reference(
        &mut self,
        place: MaybeLabelledPlace<'vir>,
        own: Option<NodeLp<'vir>>,
        fold_or_unfold: FoldOrUnfold,
    ) -> EncodeResult<'vir, (), E> {
        let label = match place {
            MaybeLabelledPlace::Labelled(snap) => Some(self.get_location_label(snap.at())),
            MaybeLabelledPlace::Current(_) => None,
        };
        let base = place.place();
        if base.is_shared_ref(self.pcg_ctxt()) || base.projects_shared_ref(self.pcg_ctxt()) {
            return Ok(());
        }
        let encoded = self.encode_place(base)?;
        let place_ty = encoded.ty;
        let ref_p = self
            .vcx
            .maybe_apply_label(encoded.expr.expect_predicate(), label);
        let data = self.ty_use_impure(place_ty.ty);
        if data.specifics.is_opaque() {
            return Err(unsupported_opaque(place_ty.ty, self.current_span()));
        }
        let stmts = match fold_or_unfold {
            FoldOrUnfold::Unfold => data.unfold(place_ty.variant_index, ref_p, None, None, label),
            FoldOrUnfold::Fold => data.fold(place_ty.variant_index, ref_p, None, None, label),
        };
        let is_mut_ref = matches!(place_ty.ty.kind(), ty::Ref(_, _, mir::Mutability::Mut));
        match own {
            Some(own) if self.ipir.is_some() && is_mut_ref => {
                let node = self.ipir_node(own, Some(LifetimePosition::new(0)));
                self.ref_folds_ipir_as(place, stmts, Some(node))
            }
            _ => {
                self.stmts(stmts);
                Ok(())
            }
        }
    }

    /// Whether the planner follows the predicates of `node`: a local node
    /// with own predicates that is not a future node.
    fn is_planned_node(&self, node: NodeLp<'vir>) -> bool {
        node.label() != Some(LifetimeProjectionLabel::Future) && self.has_own_predicates(node)
    }

    /// Whether the planner encodes `edge` as the PCG's action on it is: an
    /// edge that involves places (a borrow, a deref, an expansion of a place,
    /// an unsizing cast) or wands (a call, a loop).
    fn planned_by_action(edge: &BorrowPcgEdge<'vir>) -> bool {
        match edge.kind() {
            BorrowPcgEdgeKind::BorrowPcgExpansion(expansion) => {
                matches!(expansion.base(), PcgNode::Place(_))
            }
            BorrowPcgEdgeKind::BorrowFlow(flow) => {
                if let BorrowFlowEdgeKind::Assignment(assignment) = flow.kind() {
                    matches!(
                        assignment.cast_kind(),
                        Some(mir::CastKind::PointerCoercion(
                            ty::adjustment::PointerCoercion::Unsize,
                            _
                        ))
                    )
                } else {
                    false
                }
            }
            BorrowPcgEdgeKind::Aggregate(_) => false,
            _ => true,
        }
    }

    /// Emits the operations of the planner's `decision`; `decisions` are all
    /// of the point's, `renames` its renames (the names of the nodes of the
    /// graph before the point are renamed in the decisions).
    fn emit_planned(
        &mut self,
        pcg: &Pcg<'_, 'vir>,
        edges: &[PlanEdge<'vir>],
        decision: &Decision,
        decisions: &[Decision],
        renames: &FxHashMap<String, String>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, (), E> {
        let edge = &edges[decision.edge];
        if edge.by_action {
            return self.emit_by_action(pcg, edge, decision.step, edge_to_loop);
        }
        let ctxt = self.pcg_ctxt();
        let step = decision.step;
        // The name of a node in the decisions.
        let planned_name = |node: NodeLp<'vir>| {
            let node: PcgNode<'vir> = node.into();
            let n = node.display_string(ctxt);
            match step {
                Step::Remove => renames.get(&n).cloned().unwrap_or(n),
                Step::Add => n,
            }
        };
        let made = |node: NodeLp<'vir>| decision.made.contains(&planned_name(node));
        let any_made = !decision.made.is_empty();
        // The children of the future edges from the children of a node that
        // the point adds, which fold the node once all are added.
        let kind = self.ipir_edge_kind(edge.edge.kind());
        let from_expansion = kind == "flow future FromExpansion";
        let group = if from_expansion {
            let target = &edge.blocking;
            let group = decisions
                .iter()
                .filter(|d| {
                    d.step == step
                        && edges[d.edge].blocking == *target
                        && self.ipir_edge_kind(edges[d.edge].edge.kind()) == kind
                })
                .collect::<Vec<_>>();
            // Only the last of them folds.
            if !std::ptr::eq(*group.last().unwrap(), decision) {
                return Ok(());
            }
            Some(group)
        } else {
            None
        };
        // Whether a decision of `group` gives `child` its predicates back.
        let decisions_made = |group: &Vec<&Decision>, child: NodeLp<'vir>| {
            group.iter().any(|d| d.made.contains(&planned_name(child)))
        };
        let cond = self.edge_condition(&edge.edge);
        let stmts = self.block(|this| -> EncodeResult<'vir, (), E> {
            match edge.edge.kind() {
                BorrowPcgEdgeKind::BorrowPcgExpansion(expansion)
                    if let PcgNode::LifetimeProjection(base) = expansion.base() =>
                {
                    let children = expansion
                        .expansion()
                        .into_iter()
                        .filter_map(|child| match child {
                            PcgNode::LifetimeProjection(child) => Child::of_place(base, child),
                            PcgNode::Place(_) => None,
                        })
                        .collect::<Vec<_>>();
                    match step {
                        Step::Add if this.is_planned_node(base) => {
                            this.fold_or_unfold_node(base, &children, FoldOrUnfold::Unfold)?
                        }
                        Step::Remove if made(base) => {
                            this.fold_or_unfold_node(base, &children, FoldOrUnfold::Fold)?
                        }
                        _ => {}
                    }
                }
                BorrowPcgEdgeKind::Aggregate(aggregate) => {
                    let target = aggregate.target();
                    if this.is_planned_node(target) && any_made {
                        let sources = this.aggregate_parts(aggregate, target);
                        match step {
                            Step::Add => {
                                this.fold_or_unfold_node(target, &sources, FoldOrUnfold::Fold)?
                            }
                            Step::Remove => {
                                // What is behind a reference in the target
                                // returns to a lender along its future edge
                                // (see `aggregate`'s action).
                                let which = if this.returns_to_lender(target) {
                                    Positions::TopLevel
                                } else {
                                    Positions::All
                                };
                                this.fold_or_unfold_node_as(
                                    target,
                                    &sources,
                                    FoldOrUnfold::Unfold,
                                    None,
                                    which,
                                )?
                            }
                        }
                    }
                }
                // A reborrow's node holds its referent's predicates.
                BorrowPcgEdgeKind::BorrowFlow(flow)
                    if matches!(
                        flow.kind(),
                        BorrowFlowEdgeKind::BorrowOutlives {
                            regions_equal: true
                        }
                    ) && any_made
                        && let Some(referent) = local_node(flow.long()) =>
                {
                    let child = Child {
                        node: referent,
                        part: Part::Referent,
                    };
                    let fold_or_unfold = match step {
                        Step::Add => FoldOrUnfold::Fold,
                        Step::Remove => FoldOrUnfold::Unfold,
                    };
                    this.fold_or_unfold_node(flow.short(), &[child], fold_or_unfold)?;
                }
                // A restored node folds from its children's future edges, and
                // unfolds into them again when the edges are removed.
                BorrowPcgEdgeKind::BorrowFlow(flow) if let Some(group) = &group => {
                    let target = flow.short();
                    let children = group
                        .iter()
                        .flat_map(|d| edges[d.edge].edge.blocked_nodes(ctxt))
                        .filter_map(|node| match node {
                            PcgNode::LifetimeProjection(rp) => local_node(rp),
                            PcgNode::Place(_) => None,
                        })
                        .filter(|&child| step == Step::Add || decisions_made(group, child))
                        .filter_map(|child| Child::of_place(target, child))
                        .collect::<Vec<_>>();
                    if this.is_planned_node(target) {
                        let fold_or_unfold = match step {
                            Step::Add => FoldOrUnfold::Fold,
                            Step::Remove => FoldOrUnfold::Unfold,
                        };
                        if !children.is_empty() {
                            this.fold_or_unfold_node(target, &children, fold_or_unfold)?;
                        }
                    }
                }
                // A borrower gives its lender back what it holds of it, and
                // takes it again when the edge is removed.
                BorrowPcgEdgeKind::BorrowFlow(flow)
                    if flow.kind().is_future_from_borrow()
                        && any_made
                        && let Some(borrower) = local_node(flow.long()) =>
                {
                    let lender = Child {
                        node: flow.short(),
                        part: Part::Referent,
                    };
                    let fold_or_unfold = match step {
                        Step::Add => FoldOrUnfold::Unfold,
                        Step::Remove => FoldOrUnfold::Fold,
                    };
                    this.fold_or_unfold_node(borrower, &[lender], fold_or_unfold)?;
                }
                // Any other edge passes the predicates it takes on to the
                // nodes it gives predicates to.
                _ if any_made => {
                    let ends = |nodes: Vec<PcgNode<'vir>>, names: &[String]| {
                        nodes
                            .into_iter()
                            .filter_map(|node| match node {
                                PcgNode::LifetimeProjection(rp) => local_node(rp),
                                PcgNode::Place(_) => None,
                            })
                            .filter(|&node| names.contains(&planned_name(node)))
                            .map(|node| this.ipir_node(node, None))
                            .collect::<Vec<_>>()
                    };
                    let blocked = edge.edge.blocked_nodes(ctxt).collect::<Vec<_>>();
                    let blocking = edge
                        .edge
                        .blocked_by_nodes(ctxt)
                        .map(|n| n.into())
                        .collect::<Vec<_>>();
                    let (from, to) = match step {
                        Step::Add => (blocked, blocking),
                        Step::Remove => (blocking, blocked),
                    };
                    let from = ends(from, &decision.used);
                    let to = ends(to, &decision.made);
                    if !from.is_empty() && !to.is_empty() {
                        this.ipir_event(IpirOp::Transfer { from, to });
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        comment!(
            self,
            "(planner) {} {}",
            match step {
                Step::Remove => "removed",
                Step::Add => "added",
            },
            edge.edge.to_short_string(ctxt)
        );
        self.emit_under_condition(&cond, stmts);
        Ok(())
    }
}

/// Whether the place `inner` is strictly inside the place `outer`: a field,
/// variant, referent or element of it, or of a place inside it.
fn is_inside<'a>(inner: Place<'a>, outer: Place<'a>) -> bool {
    inner.local == outer.local
        && inner.projection.len() > outer.projection.len()
        && inner.projection[..outer.projection.len()] == outer.projection[..]
}
