//! The steps that encode the actions of a PCG phase.
//!
//! Each action is planned once, in the PCG's order, into steps that generate
//! no code yet (`plan_action`). Each kind of step has an effects function,
//! which the scheduler orders the steps by, and an emit function. Steps are
//! emitted in the scheduled order; predicate keys are read only then.

use pcg::{
    action::{BorrowPcgAction, PcgAction},
    borrow_pcg::{
        FunctionData, FunctionShapeNode, GeneralizedLifetime,
        action::{BorrowPcgActionKind, PermissionSemantics},
        borrow_pcg_edge::BorrowPcgEdge,
        borrow_pcg_expansion::BorrowPcgExpansion,
        edge::{
            abstraction::{AbstractionEdge, FunctionCallOrLoop},
            aggregate::AggregateEdge,
            borrow_flow::BorrowFlowEdgeKind,
            deref::DerefEdge,
            kind::BorrowPcgEdgeKind,
        },
        edge_data::{EdgeData, NodeReplacement},
        graph::BorrowsGraph,
        region_projection::{
            ExtractRegionsCtxt, Generalized, LifetimeProjection, LifetimeProjectionLabel,
            PlaceOrConst,
        },
        state::BorrowsState,
    },
    coupling::PcgCoupledEdgeKind,
    free_pcs::RepackOp,
    pcg::{CapabilityKind, PcgNode},
    utils::{
        CompilerCtxt, HasPlace, Place, display::DisplayWithCtxt, maybe_old::MaybeLabelledPlace,
    },
};
use prusti_rustc_interface::{
    index::{Idx, IndexVec},
    middle::{mir, ty},
};
use rustc_hash::{FxHashMap, FxHashSet};
use task_encoder::{EncodeFullError, TaskEncoder};
use vir::CastType;

use super::{
    Child, Coercion, EdgeAction, FoldOrUnfold, Footprint, ImpureEncVisitor, NodeLp, Part,
    PlaceRead, ReturnedBy, aggregated_into, local_node,
    scheduler::{Effects, Held, Renames, Resource, renamed_nodes},
};
use crate::encoders::{
    MirBuiltinUseCastEnc, MirBuiltinUseCastTask, WandEnc, WandEncOutput, WandEncTask,
    builtin::MirBuiltinUseCastOutput,
    mir_shared::{EncodeResult, PureRvalueEnc, unsupported_opaque},
    ty::RustTyDecomposition,
};

/// A step of the encoding of a PCG action.
pub(super) enum Step<'a, 'vir> {
    /// The new names of renamed nodes hold what the old names held.
    Rename(&'a [NodeReplacement<'vir>]),
    /// Folds `base` from its `children` or unfolds it into them; with a
    /// `coercion`, `base` is its result, whose predicates are the operand's
    /// once the coercion is undone.
    Node {
        base: NodeLp<'vir>,
        children: Vec<Child<'vir>>,
        fold_or_unfold: FoldOrUnfold,
        coercion: Option<Coercion<'vir>>,
    },
    /// `to` takes `from`'s predicates as they are; emits nothing.
    Move {
        from: NodeLp<'vir>,
        to: NodeLp<'vir>,
    },
    /// Undoes the `&mut` unsizing coercion `result = operand as _`, when the
    /// edge between the references' own lifetimes is removed.
    UndoUnsize {
        operand: MaybeLabelledPlace<'vir>,
        result: MaybeLabelledPlace<'vir>,
        cast: MirBuiltinUseCastOutput<'vir>,
    },
    /// An expired `&mut` borrow gives back the lent place by unfolding the
    /// reference `assigned`, whose predicate `reference` holds.
    GiveBack {
        assigned: MaybeLabelledPlace<'vir>,
        held: bool,
        reference: Option<NodeLp<'vir>>,
        lent: MaybeLabelledPlace<'vir>,
    },
    /// Unfolds a reference or a box into its referent, or folds it again.
    Deref {
        edge: &'a BorrowPcgEdge<'vir>,
        deref: &'a DerefEdge<'vir>,
        fold_or_unfold: FoldOrUnfold,
    },
    /// Unfolds the owned predicate of `base` into its parts, or folds it.
    Expand {
        edge: &'a BorrowPcgEdge<'vir>,
        expansion: &'a BorrowPcgExpansion<'vir>,
        base: MaybeLabelledPlace<'vir>,
        fold_or_unfold: FoldOrUnfold,
    },
    /// Applies the wand with index `wand` among those of the call in `block`.
    ApplyWand {
        block: mir::BasicBlock,
        function: FunctionData<'vir>,
        wand: usize,
    },
    /// Packages or applies the wand of a loop.
    Loop {
        edge: PcgCoupledEdgeKind<'vir>,
        add: bool,
        edge_to_loop: bool,
    },
    /// Exhales the owned predicate of `place`.
    Weaken {
        place: Place<'vir>,
        for_storage_dead: bool,
    },
    /// Unfolds or folds the owned predicate of a place.
    Repack(&'a RepackOp<'vir>),
    Comment(String),
}

/// The steps of an action, and the edge whose condition guards them.
pub(super) struct Plan<'a, 'vir> {
    pub(super) guard: Option<&'a BorrowPcgEdge<'vir>>,
    pub(super) steps: Vec<Step<'a, 'vir>>,
}

/// What planning a phase's actions knows about the phase besides its
/// `PhaseState`. A package script plans its unblock graph with its own.
#[derive(Default)]
pub(super) struct PlanningCtxt<'vir> {
    /// The nodes renamed by the actions before the one being planned, in the
    /// PCG's order: new names by names at the start.
    pub(super) renames: Renames<'vir>,
    /// The future nodes the phase makes current, with their current names.
    pub(super) currents: FxHashMap<NodeLp<'vir>, NodeLp<'vir>>,
}

impl<'vir> PlanningCtxt<'vir> {
    /// Records the renames of an action.
    pub(super) fn record_renames(&mut self, renamed: &[NodeReplacement<'vir>]) {
        for replacement in renamed {
            if let (PcgNode::LifetimeProjection(from), PcgNode::LifetimeProjection(to)) =
                (replacement.from(), replacement.to())
                && let (Some(from), Some(to)) = (local_node(from), local_node(to))
            {
                for name in self.renames.values_mut() {
                    if *name == from {
                        *name = to;
                    }
                }
                self.renames.entry(from).or_insert(to);
            }
        }
    }

    /// The name of `borrower`, a node at the start of the phase, when the
    /// take from it is planned: its current name if the phase makes it
    /// current, else its name after the actions before.
    pub(super) fn borrower_name(&self, borrower: NodeLp<'vir>) -> NodeLp<'vir> {
        self.currents
            .get(&borrower)
            .or_else(|| self.renames.get(&borrower))
            .copied()
            .unwrap_or(borrower)
    }
}

impl<'vir> Step<'_, 'vir> {
    fn node(base: NodeLp<'vir>, children: Vec<Child<'vir>>, fold_or_unfold: FoldOrUnfold) -> Self {
        Step::Node {
            base,
            children,
            fold_or_unfold,
            coercion: None,
        }
    }
}

impl<'a, 'vir> Plan<'a, 'vir> {
    pub(super) fn unguarded(steps: Vec<Step<'a, 'vir>>) -> Self {
        Self { guard: None, steps }
    }
}

impl<'vir, 'enc, E: TaskEncoder> ImpureEncVisitor<'vir, 'enc, E> {
    /// The steps of `action`.
    pub(super) fn plan_action<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        action: &'a PcgAction<'vir>,
        after: &BorrowsGraph<'vir>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, Plan<'a, 'vir>, E> {
        let renamed = renamed_nodes(action);
        Ok(match action {
            PcgAction::Borrow(_) if !renamed.is_empty() => {
                let mut steps = Vec::new();
                self.plan_renames(cx, renamed, &mut steps)?;
                Plan::unguarded(steps)
            }
            PcgAction::Borrow(action) => {
                self.plan_borrow_action(cx, action, after, edge_to_loop)?
            }
            PcgAction::Owned(action) => Plan::unguarded(self.plan_repack(action.kind())?),
        })
    }

    fn plan_borrow_action<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        action: &'a BorrowPcgAction<'vir>,
        after: &BorrowsGraph<'vir>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, Plan<'a, 'vir>, E> {
        let mut steps = Vec::new();
        match action.kind() {
            // Replacing or forgetting an edge moves no permissions.
            BorrowPcgActionKind::ReplaceEdge { .. }
            | BorrowPcgActionKind::RemoveEdge {
                semantics: PermissionSemantics::Ignore,
                ..
            } => {}
            BorrowPcgActionKind::RemoveEdge { edge, .. } => {
                return self.plan_edge(
                    cx,
                    edge,
                    EdgeAction::Remove(PermissionSemantics::Return),
                    Some(after),
                    edge_to_loop,
                );
            }
            BorrowPcgActionKind::AddEdge { edge } => {
                return self.plan_edge(cx, edge, EdgeAction::Add, Some(after), edge_to_loop);
            }
            BorrowPcgActionKind::Weaken(weaken)
                if matches!(
                    weaken.from_cap(),
                    CapabilityKind::Exclusive | CapabilityKind::ShallowExclusive
                ) && matches!(weaken.to_cap(), None | Some(CapabilityKind::Write)) =>
            {
                steps.push(Step::Weaken {
                    place: weaken.place(),
                    for_storage_dead: weaken.is_for_storage_dead(),
                });
            }
            other => steps.push(Step::Comment(format!("(ignoring) {other:?}"))),
        }
        Ok(Plan::unguarded(steps))
    }

    /// The steps of renames: a future node that becomes current is folded
    /// from its parts and takes what its borrowers hold.
    fn plan_renames<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        renamed: &'a [NodeReplacement<'vir>],
        steps: &mut Vec<Step<'a, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        steps.push(Step::Rename(renamed));
        cx.record_renames(renamed);
        let made_current = renamed
            .iter()
            .filter_map(|replacement| match (replacement.from(), replacement.to()) {
                (PcgNode::LifetimeProjection(from), PcgNode::LifetimeProjection(to)) => {
                    Some((local_node(from)?, local_node(to)?))
                }
                _ => None,
            })
            .filter(|(from, to)| {
                from.label() == Some(LifetimeProjectionLabel::Future) && to.label().is_none()
            })
            .collect::<Vec<_>>();
        self.plan_fold_from_parts(cx, &made_current, steps);
        for (from, to) in made_current {
            self.plan_take_from_borrowers(cx, from, to, steps)?;
        }
        Ok(())
    }

    /// Folds the nodes made current from the parts whose `FromExpansion`
    /// edges lead into them.
    fn plan_fold_from_parts(
        &mut self,
        cx: &PlanningCtxt<'vir>,
        made_current: &[(NodeLp<'vir>, NodeLp<'vir>)],
        steps: &mut Vec<Step<'_, 'vir>>,
    ) {
        for &(from, to) in made_current {
            let children = self.expansion_parts_of_future(cx, from, to);
            if !children.is_empty() {
                steps.push(Step::node(to, children, FoldOrUnfold::Fold));
            }
        }
    }

    /// Gives the future node `node`, made current as `current`, what the
    /// borrowers with `FromBorrow` edges into it hold (see
    /// `future_borrowers`).
    fn plan_take_from_borrowers(
        &mut self,
        cx: &PlanningCtxt<'vir>,
        node: NodeLp<'vir>,
        current: NodeLp<'vir>,
        steps: &mut Vec<Step<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        for source in self.future_borrowers(cx, node) {
            let borrower = match source {
                ReturnedBy::Borrower(borrower) => borrower,
                // The referent's predicates are `current`'s, as they are.
                ReturnedBy::Referent(referent) => {
                    steps.push(Step::Move {
                        from: cx.borrower_name(referent),
                        to: current,
                    });
                    continue;
                }
            };
            // A coercion's result gives back its borrows once undone.
            let coercion = self.coercion_of(borrower.base())?;
            let borrower = cx.borrower_name(borrower);
            let lender = Child {
                node: current,
                part: Part::Referent,
            };
            let ty = borrower.base().place().ty(self.pcg_ctxt()).ty;
            if !matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut))
                && self.plan_hand_back_through_parts(cx, borrower, lender, steps)
            {
                continue;
            }
            steps.push(Step::Node {
                base: borrower,
                children: vec![lender],
                fold_or_unfold: FoldOrUnfold::Unfold,
                coercion,
            });
        }
        Ok(())
    }

    /// If `holder` (not a `&mut`) got its contents by an aggregate edge,
    /// unfolds it into the operands, and each `&mut` part into `lender`,
    /// recursing into nested aggregates. Returns whether it did.
    fn plan_hand_back_through_parts(
        &mut self,
        cx: &PlanningCtxt<'vir>,
        holder: NodeLp<'vir>,
        lender: Child<'vir>,
        steps: &mut Vec<Step<'_, 'vir>>,
    ) -> bool {
        let Some(aggregate) = self.holder_aggregate(cx, holder) else {
            return false;
        };
        steps.push(Step::node(
            holder,
            self.aggregate_operand_nodes(&aggregate, holder),
            FoldOrUnfold::Unfold,
        ));
        for part in self.aggregate_parts(&aggregate, holder) {
            let ty = part.node.base().place().ty(self.pcg_ctxt()).ty;
            if matches!(ty.kind(), ty::Ref(_, _, mir::Mutability::Mut)) {
                steps.push(Step::node(part.node, vec![lender], FoldOrUnfold::Unfold));
            } else {
                self.plan_hand_back_through_parts(cx, part.node, lender, steps);
            }
        }
        true
    }

    /// The parts of `aggregate` and the other nodes of their places, also
    /// those whose edges into `target` the PCG removed.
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

    /// The node of the holder of `edge`'s borrow, if it has one.
    pub(super) fn borrow_holder(
        &self,
        edge: &BorrowPcgEdge<'vir>,
        has_holder: bool,
    ) -> Option<NodeLp<'vir>> {
        if !has_holder {
            return None;
        }
        edge.blocked_by_nodes(self.pcg_ctxt())
            .find_map(|node| match node {
                PcgNode::LifetimeProjection(node) => Some(node),
                PcgNode::Place(_) => None,
            })
    }

    /// The steps of adding or removing `edge`, guarded by its condition.
    /// `after` is `None` in an unblock graph.
    pub(super) fn plan_edge<'a>(
        &mut self,
        cx: &mut PlanningCtxt<'vir>,
        edge: &'a BorrowPcgEdge<'vir>,
        edge_action: EdgeAction,
        after: Option<&BorrowsGraph<'vir>>,
        edge_to_loop: bool,
    ) -> EncodeResult<'vir, Plan<'a, 'vir>, E> {
        let mut steps = Vec::new();
        let ctxt = self.pcg_ctxt();
        match edge.kind() {
            // Removing `x = &mut y` gives `y` back.
            BorrowPcgEdgeKind::Borrow(borrow) if borrow.is_mut() && edge_action.is_remove() => {
                let mut assigned = borrow.assigned_ref();
                // A reference with a labelled node is read at that label.
                if let MaybeLabelledPlace::Current(place) = assigned
                    && let Some(PcgNode::LifetimeProjection(node)) =
                        edge.blocked_by_nodes(ctxt).next()
                    && let Some(LifetimeProjectionLabel::Location(at)) = node.label()
                {
                    assigned = MaybeLabelledPlace::new(place, Some(at));
                }
                let holder = self.borrow_holder(edge, borrow.holder().is_some());
                let reference = match holder {
                    // Unfold the holder down to the reference first, unless
                    // the graph at the start of the phase expands it. The
                    // phase's unfolds of a node are merged (see
                    // `merge_shared`).
                    Some(holder) => {
                        let path = self.holder_path(holder, assigned);
                        for &(node, child) in &path {
                            if !self.expanded_at_phase_start(cx, node) {
                                steps.push(Step::node(node, vec![child], FoldOrUnfold::Unfold));
                            }
                        }
                        path.last().map(|(_, child)| child.node)
                    }
                    None => self.borrow_holder(edge, true),
                };
                steps.push(Step::GiveBack {
                    assigned,
                    held: holder.is_some(),
                    reference,
                    lent: borrow.blocked_place(),
                });
            }
            // When `slice = &mut array as _` expires, the coercion is undone.
            BorrowPcgEdgeKind::BorrowFlow(borrow_flow)
                if let BorrowFlowEdgeKind::Assignment(assignment_data) = borrow_flow.kind()
                    && let Some(
                        kind @ mir::CastKind::PointerCoercion(
                            ty::adjustment::PointerCoercion::Unsize,
                            _,
                        ),
                    ) = assignment_data.cast_kind()
                    && edge_action.is_remove() =>
            {
                let (long, short) = (borrow_flow.long(), borrow_flow.short());
                let PlaceOrConst::Place(src) = long.base() else {
                    unreachable!();
                };
                let src = src.as_local_place().unwrap();
                let dst = short.base();
                let ctxt = CompilerCtxt::new(self.body, self.vcx.tcx(), ());
                let (src_ty, dst_ty) = (src.ty(ctxt).ty, dst.ty(ctxt).ty);
                // Only `&mut T -> &mut U` is undone, once, by the edge between
                // the references' own lifetimes (index 0).
                if matches!(dst_ty.kind(), ty::TyKind::Ref(_, _, ty::Mutability::Mut))
                    && long.region_idx().index() == 0
                    && short.region_idx().index() == 0
                {
                    let cast = self.deps.require_dep::<MirBuiltinUseCastEnc>(
                        MirBuiltinUseCastTask::new(
                            RustTyDecomposition::from_ty(dst_ty, self.context()),
                            kind,
                            RustTyDecomposition::from_ty(src_ty, self.context()),
                        ),
                    )?;
                    steps.push(Step::UndoUnsize {
                        operand: src,
                        result: dst,
                        cast,
                    });
                }
            }
            // An aggregate edge joins the parts' nodes into the value's.
            BorrowPcgEdgeKind::Aggregate(aggregate) => {
                let target = aggregate.target();
                // An aggregate into a future node is added when its target is
                // lent or expanded: the node takes the predicates once current.
                if edge_action.moves_permissions()
                    && !(edge_action.is_add()
                        && target.label() == Some(LifetimeProjectionLabel::Future))
                {
                    let mut children = self.aggregate_operand_nodes(aggregate, target);
                    if edge_action.is_remove() {
                        children.extend(self.held_reference_parts(aggregate));
                    }
                    steps.push(Step::node(
                        target,
                        children,
                        FoldOrUnfold::for_joining_action(edge_action),
                    ));
                }
            }
            // `*x↓'b -> y↓'b` for `y = &mut *x` moves the referent's
            // predicates into the reborrow's; a `FromBorrow` edge gives them
            // back.
            BorrowPcgEdgeKind::BorrowFlow(borrow_flow)
                if matches!(
                    borrow_flow.kind(),
                    BorrowFlowEdgeKind::BorrowOutlives {
                        regions_equal: true
                    }
                ) && edge_action.is_add() =>
            {
                let children = local_node(borrow_flow.long())
                    .map(|node| Child {
                        node,
                        part: Part::Referent,
                    })
                    .into_iter()
                    .collect();
                steps.push(Step::node(
                    borrow_flow.short(),
                    children,
                    FoldOrUnfold::Fold,
                ));
            }
            // A `FromBorrow` edge into a current node, e.g. `y|'a -> (*x)|'a`
            // added by a package, gives the lender what the borrower holds.
            BorrowPcgEdgeKind::BorrowFlow(borrow_flow)
                if borrow_flow.kind().is_future_from_borrow()
                    && borrow_flow.short().label() != Some(LifetimeProjectionLabel::Future)
                    && edge_action.is_add() =>
            {
                if let Some(borrower) = local_node(borrow_flow.long()) {
                    steps.push(Step::node(
                        borrower,
                        vec![Child {
                            node: borrow_flow.short(),
                            part: Part::Referent,
                        }],
                        FoldOrUnfold::Unfold,
                    ));
                }
            }
            BorrowPcgEdgeKind::Deref(deref) => steps.push(Step::Deref {
                edge,
                deref,
                fold_or_unfold: FoldOrUnfold::for_action(edge_action),
            }),
            // A lifetime projection's expansion unfolds it into its parts (see
            // `expansion_moves_predicates` for when removing one folds it).
            BorrowPcgEdgeKind::BorrowPcgExpansion(expansion)
                if let PcgNode::LifetimeProjection(base) = expansion.base()
                    && self.expansion_moves_predicates(base, edge_action, after) =>
            {
                let children = expansion
                    .expansion()
                    .into_iter()
                    .filter_map(|child| match child {
                        PcgNode::LifetimeProjection(child) => Child::of_place(base, child),
                        PcgNode::Place(_) => None,
                    })
                    .collect();
                steps.push(Step::node(
                    base,
                    children,
                    FoldOrUnfold::for_action(edge_action),
                ));
            }
            BorrowPcgEdgeKind::BorrowPcgExpansion(expansion)
                if let PcgNode::Place(base) = expansion.base() =>
            {
                steps.push(Step::Expand {
                    edge,
                    expansion,
                    base,
                    fold_or_unfold: FoldOrUnfold::for_action(edge_action),
                });
            }
            // Removing a call's edge applies the wands that cover it. A wand
            // can cover several edges (Viper has no hyperwands), whose
            // applications are merged into one (see `merge_shared`). No wand
            // covers an edge into an argument's post-state that the
            // postcondition gives back.
            BorrowPcgEdgeKind::Coupled(PcgCoupledEdgeKind(FunctionCallOrLoop::FunctionCall(
                call_edge,
            ))) => {
                let call = call_edge.metadata();
                let block = call.location().block;
                if edge_action.is_remove() && !self.wandless_calls.contains(&block) {
                    // TODO: closures
                    let function = call.function_data().unwrap();
                    for wand in self.covering_wands(block, function, edge)? {
                        steps.push(Step::ApplyWand {
                            block,
                            function,
                            wand,
                        });
                    }
                }
            }
            BorrowPcgEdgeKind::Abstraction(at @ AbstractionEdge::Loop(_)) => {
                steps.push(Step::Loop {
                    edge: at.clone().into_singleton_coupled_edge(),
                    add: edge_action.is_add(),
                    edge_to_loop,
                });
            }
            other => steps.push(Step::Comment(format!(
                "(ignoring) {edge_action:?} {other:?}"
            ))),
        }
        Ok(Plan {
            guard: Some(edge),
            steps,
        })
    }

    /// The steps of the owned action `repack_op`.
    fn plan_repack<'a>(
        &mut self,
        repack_op: &'a RepackOp<'vir>,
    ) -> EncodeResult<'vir, Vec<Step<'a, 'vir>>, E> {
        let mut steps = vec![Step::Comment(format!("[PCG] {repack_op:?}"))];
        match repack_op {
            // Collapsing an already exhaled place is a no-op.
            RepackOp::Collapse(collapse) if collapse.capability() == CapabilityKind::Write => {}
            RepackOp::Expand(expand) if expand.capability() == CapabilityKind::Write => {
                steps.push(Step::Comment(format!(
                    "expected RepackOp::Collapse but got {repack_op:?}"
                )));
            }
            RepackOp::Expand(_) | RepackOp::Collapse(_) => steps.push(Step::Repack(repack_op)),
            RepackOp::Weaken(weaken)
                if matches!(
                    weaken.from_cap(),
                    CapabilityKind::Exclusive | CapabilityKind::ShallowExclusive
                ) && weaken.to_cap().is_write() =>
            {
                steps.push(Step::Weaken {
                    place: weaken.place(),
                    for_storage_dead: weaken.is_for_storage_dead(),
                });
            }
            RepackOp::RegainLoanedCapability(..) | RepackOp::StorageDead(..) => {
                steps.push(Step::Comment(format!("ignored repack op: {repack_op:?}")));
            }
            RepackOp::Weaken(weaken)
                if weaken.from_cap().is_exclusive()
                    && matches!(
                        weaken.to_cap(),
                        CapabilityKind::Read | CapabilityKind::ShallowExclusive
                    ) =>
            {
                steps.push(Step::Comment(format!("ignored repack op: {repack_op:?}")));
            }
            other => {
                return Err(EncodeFullError::internal(
                    format!("unexpected PCG operation {other:?}"),
                    vec![self.current_span()],
                ));
            }
        }
        Ok(steps)
    }

    /// The effects of `step`. `held`: what is held before it in the PCG's
    /// order.
    pub(super) fn step_effects(
        &mut self,
        step: &Step<'_, 'vir>,
        held: &Held<'_, 'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        Ok(match step {
            Step::Rename(renamed) => self.rename_effects(renamed, held)?,
            Step::Node {
                base,
                children,
                fold_or_unfold,
                coercion,
            } => {
                let mut effects = self.node_effects(*base, children, *fold_or_unfold)?;
                if coercion.is_some() {
                    effects.requires.push(Resource::Uncast(base.base().place()));
                }
                effects
            }
            Step::Move { from, to } => self.move_effects(*from, *to)?,
            Step::GiveBack {
                assigned,
                held,
                reference,
                lent,
            } => self.give_back_effects(*assigned, *held, *reference, *lent)?,
            Step::Deref {
                edge,
                deref,
                fold_or_unfold,
            } => self.deref_effects(edge, deref, *fold_or_unfold)?,
            Step::Expand {
                expansion,
                base,
                fold_or_unfold,
                ..
            } => expand_effects(expansion, *base, *fold_or_unfold),
            Step::ApplyWand {
                block,
                function,
                wand,
            } => self.apply_wand_effects(*block, *function, *wand)?,
            Step::Weaken {
                place,
                for_storage_dead,
            } => weaken_effects(*place, *for_storage_dead),
            Step::Repack(repack_op) => self.repack_effects(repack_op),
            Step::UndoUnsize { result, .. } => Effects {
                produces: vec![Resource::Uncast(result.place())],
                ..Effects::default()
            },
            Step::Loop { .. } | Step::Comment(_) => Effects::default(),
        })
    }

    /// Emits `plan`'s steps under its guard's condition, which also guards
    /// what they add to a package's `footprint`.
    pub(super) fn emit_plan(
        &mut self,
        plan: &Plan<'_, 'vir>,
        borrows_state: &BorrowsState<'_, 'vir>,
        mut footprint: Option<&mut Footprint<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        let Some(edge) = plan.guard else {
            return self.emit_steps(&plan.steps, borrows_state, footprint);
        };
        let cond_conjuncts = self.edge_condition(edge);
        let cond = self.vcx.mk_conj(self.vcx.alloc_slice(&cond_conjuncts));
        let parts = footprint
            .as_ref()
            .map_or(0, |footprint| footprint.parts.len());
        let stmts = self.block(|self_| {
            self_.emit_steps(&plan.steps, borrows_state, footprint.as_deref_mut())?;
            comment!(
                self_,
                "(PCG) handled edge: {}",
                edge.to_short_string(self_.pcg_ctxt())
            );
            Ok(())
        })?;
        if let Some(footprint) = footprint
            && !cond_conjuncts.is_empty()
            && footprint.parts.len() > parts
        {
            let added = self.vcx.mk_conj(&footprint.parts.split_off(parts));
            let guarded = self
                .vcx
                .mk_bin_op_expr(vir::BinOpKind::Implies, cond, added);
            footprint.parts.push(guarded.downcast_ty());
        }
        if cond_conjuncts.is_empty()
            || stmts
                .iter()
                .all(|stmt| matches!(stmt.kind, vir::StmtKindData::Comment(_)))
        {
            self.stmts(stmts);
            return Ok(());
        }
        let stmts = self.vcx.alloc_slice(&stmts);
        self.stmt(self.vcx.mk_if_stmt(cond, stmts, &[]));
        Ok(())
    }

    fn emit_steps(
        &mut self,
        steps: &[Step<'_, 'vir>],
        borrows_state: &BorrowsState<'_, 'vir>,
        mut footprint: Option<&mut Footprint<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        // A package script reads current places before the package.
        let label = footprint.as_ref().map(|footprint| footprint.label);
        for step in steps {
            match step {
                Step::Rename(renamed) => self.rename_created(renamed),
                Step::Node {
                    base,
                    children,
                    fold_or_unfold,
                    coercion,
                } => self.fold_or_unfold_node_as(*base, children, *fold_or_unfold, *coercion)?,
                Step::Move { .. } => {}
                Step::UndoUnsize { operand, cast, .. } => {
                    self.undo_unsize(*operand, *cast, label)?
                }
                Step::GiveBack { assigned, held, .. } => {
                    self.emit_give_back(*assigned, *held, footprint.is_some(), label)?
                }
                Step::Deref {
                    edge,
                    deref,
                    fold_or_unfold,
                } => {
                    let frame =
                        self.fold_or_unfold(deref.blocked_place(), *fold_or_unfold, None, label)?;
                    if let Some(footprint) = footprint.as_deref_mut()
                        && let Some(frame) = frame
                    {
                        self.fold_footprint(footprint, edge, frame)?;
                    }
                }
                Step::Expand {
                    edge,
                    expansion,
                    base,
                    fold_or_unfold,
                } => {
                    let frame =
                        self.fold_or_unfold(*base, *fold_or_unfold, Some(expansion), label)?;
                    if let Some(footprint) = footprint.as_deref_mut()
                        && let Some(frame) = frame
                    {
                        self.fold_footprint(footprint, edge, frame)?;
                    }
                }
                Step::ApplyWand {
                    block,
                    function,
                    wand,
                } => self.emit_apply_wand(*block, *function, *wand, footprint.as_deref_mut())?,
                Step::Loop {
                    edge,
                    add,
                    edge_to_loop,
                } => self.pcs_handle_wand(
                    borrows_state,
                    *add,
                    edge,
                    label,
                    *edge_to_loop,
                    footprint.as_deref_mut(),
                )?,
                Step::Weaken {
                    place,
                    for_storage_dead,
                } => self.pcg_weaken(*place, *for_storage_dead)?,
                Step::Repack(repack_op) => self.emit_repack(repack_op)?,
                Step::Comment(text) => comment!(self, "{text}"),
            }
        }
        Ok(())
    }

    /// The new names of renamed nodes are created where the old names were.
    fn rename_created(&mut self, renamed: &[NodeReplacement<'vir>]) {
        let moved = renamed
            .iter()
            .filter_map(|replacement| match (replacement.from(), replacement.to()) {
                (PcgNode::LifetimeProjection(from), PcgNode::LifetimeProjection(to)) => {
                    let (from, to) = (local_node(from)?, local_node(to)?);
                    Some((to, self.phase.created.remove(&from)?))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        self.phase.created.extend(moved);
    }

    /// Folding a current node also requires the enclosing positions'
    /// predicates, which its keys read.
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

    /// The other nodes' predicates at positions enclosing `folded`'s.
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

    /// `node`'s predicates at its outermost positions.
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

    /// `node`'s predicates at all its positions.
    fn all_positions(&mut self, node: NodeLp<'vir>) -> EncodeResult<'vir, Vec<Resource<'vir>>, E> {
        if node.label() == Some(LifetimeProjectionLabel::Future) || !self.holds_predicates(node) {
            return Ok(Vec::new());
        }
        let (_, _, positions) = self.node_positions(node)?;
        Ok(positions
            .into_iter()
            .map(|p| Resource::Ind(node, p))
            .collect())
    }

    /// Whether `node` has predicates: not behind a shared reference.
    fn holds_predicates(&self, node: NodeLp<'vir>) -> bool {
        let place = node.base().place();
        !(place.is_shared_ref(self.pcg_ctxt()) || place.projects_shared_ref(self.pcg_ctxt()))
    }
    fn rename_effects(
        &mut self,
        renamed: &[NodeReplacement<'vir>],
        held: &Held<'_, 'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let mut effects = Effects::default();
        for replacement in renamed {
            let (PcgNode::LifetimeProjection(from), PcgNode::LifetimeProjection(to)) =
                (replacement.from(), replacement.to())
            else {
                continue;
            };
            let (Some(from), Some(to)) = (local_node(from), local_node(to)) else {
                continue;
            };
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
        Ok(effects)
    }

    fn move_effects(
        &mut self,
        from: NodeLp<'vir>,
        to: NodeLp<'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let mut effects = Effects::default();
        if self.holds_predicates(from) {
            let (_, _, positions) = self.node_positions(from)?;
            for p in positions {
                effects.consumes.push(Resource::Ind(from, p));
                effects.produces.push(Resource::Ind(to, p));
            }
        }
        Ok(effects)
    }

    /// Unfolding a current reference that is not `held` reads its place,
    /// which a weaken of it must not exhale first.
    fn give_back_effects(
        &mut self,
        assigned: MaybeLabelledPlace<'vir>,
        held: bool,
        reference: Option<NodeLp<'vir>>,
        lent: MaybeLabelledPlace<'vir>,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        Ok(Effects {
            requires: match assigned {
                MaybeLabelledPlace::Current(_) if !held => vec![Resource::Place(assigned)],
                _ => Vec::new(),
            },
            consumes: match reference {
                Some(reference) => self.top_level(reference)?,
                None => Vec::new(),
            },
            produces: vec![Resource::Place(lent)],
            ..Effects::default()
        })
    }

    fn emit_give_back(
        &mut self,
        assigned: MaybeLabelledPlace<'vir>,
        held: bool,
        in_package: bool,
        label: Option<&'vir str>,
    ) -> EncodeResult<'vir, (), E> {
        let read = if held {
            // Read the reference's value, at its label if labelled.
            let read_label = match pcg::pcg::MaybeHasLocation::location(&assigned) {
                Some(at) => Some(super::BodyLabel::Snapshot(at)),
                None => self.phase_start_label(),
            };
            let state = read_label.and_then(|label| self.pcg_state_of(label));
            match (read_label, state) {
                (Some(read_label), Some(pcg)) => {
                    let current = MaybeLabelledPlace::Current(assigned.place());
                    let at = read_label.snapshot_location();
                    match self.place_read_in(current, &pcg, Some(at))? {
                        PlaceRead::Value(value) => {
                            let vir_label = self.vir_label(read_label);
                            Some(self.vcx.maybe_apply_label(value, Some(vir_label)))
                        }
                        PlaceRead::Held(_) => None,
                    }
                }
                _ => None,
            }
        }
        // A reference moved into an aggregate: its operand's value.
        else if !in_package
            && let MaybeLabelledPlace::Labelled(_) = assigned
            && let Some((pcg, start)) = self.phase.start.clone()
            && aggregated_into(pcg.borrow_pcg().graph(), assigned).is_some()
            && let PlaceRead::Value(value) =
                self.place_read_in(assigned, &pcg, Some(start.snapshot_location()))?
        {
            Some(
                self.vcx
                    .maybe_apply_label(value, Some(self.vir_label(start))),
            )
        } else {
            None
        };
        match read {
            Some(value) => {
                let ty = assigned.place().ty(self.pcg_ctxt()).ty;
                let unfold = self.ty_use_impure(ty).expect_mutref().unfold_value(value);
                self.stmts(unfold);
                Ok(())
            }
            None => self.unfold(assigned, label),
        }
    }

    /// A dereference unfolds a `&mut`'s own predicate, or a box's owned one.
    fn deref_effects(
        &mut self,
        edge: &BorrowPcgEdge<'vir>,
        deref: &DerefEdge<'vir>,
        fold_or_unfold: FoldOrUnfold,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let ctxt = self.pcg_ctxt();
        let (reference, referent) = (deref.blocked_place(), deref.deref_place());
        let place = reference.place();
        if place.is_shared_ref(ctxt) || place.projects_shared_ref(ctxt) {
            return Ok(Effects::default());
        }
        let of_reference = if matches!(
            place.ty(ctxt).ty.kind(),
            ty::Ref(_, _, mir::Mutability::Mut)
        ) {
            match edge.blocked_nodes(ctxt).find_map(|node| match node {
                PcgNode::LifetimeProjection(node) => local_node(node),
                PcgNode::Place(_) => None,
            }) {
                Some(node) => self.top_level(node)?,
                None => Vec::new(),
            }
        } else {
            vec![Resource::Place(reference)]
        };
        Ok(folding_effects(
            of_reference,
            vec![Resource::Place(referent)],
            fold_or_unfold,
        ))
    }

    /// The indices of the wands of the call in `block` that cover its edge
    /// `edge`: those with a node that the edge flows into on their left side.
    fn covering_wands(
        &mut self,
        block: mir::BasicBlock,
        function: FunctionData<'vir>,
        edge: &BorrowPcgEdge<'vir>,
    ) -> EncodeResult<'vir, Vec<usize>, E> {
        let wands = self
            .deps
            .require_dep::<WandEnc>(WandEncTask { data: function })?;
        let ctxt = self.pcg_ctxt();
        let outputs = edge
            .blocked_by_nodes(ctxt)
            .filter_map(|node| match node {
                PcgNode::LifetimeProjection(node) => Some(node),
                PcgNode::Place(_) => None,
            })
            .collect::<Vec<_>>();
        let mut covering = Vec::new();
        for (i, wand) in wands.viper_wands().iter().enumerate() {
            for &output in &outputs {
                if self.covered_by(block, &wands, wand.lhs(), output)? {
                    covering.push(i);
                    break;
                }
            }
        }
        Ok(covering)
    }

    /// Whether one of the nodes `side` of a wand of the call in `block`
    /// covers `node`, a node of the call's destination or arguments.
    fn covered_by(
        &mut self,
        block: mir::BasicBlock,
        wands: &WandEncOutput<'vir>,
        side: &[FunctionShapeNode<Generalized>],
        node: NodeLp<'vir>,
    ) -> EncodeResult<'vir, bool, E> {
        let mir::TerminatorKind::Call {
            args, destination, ..
        } = &self.body[block].terminator().kind
        else {
            unreachable!()
        };
        let side = side
            .iter()
            .copied()
            .filter(|g| {
                let place = match g.mir_local() {
                    mir::RETURN_PLACE => Some(*destination),
                    arg => args[arg.as_usize() - 1].node.place(),
                };
                place.is_some_and(|place| Place::from(place) == node.base().place())
            })
            .collect::<Vec<_>>();
        if side.is_empty() {
            return Ok(false);
        }
        let (_, nodes, positions) = self.node_positions(node)?;
        let paths = positions
            .into_iter()
            .map(|p| nodes.path(p).to_vec())
            .collect::<Vec<_>>();
        Ok(side
            .into_iter()
            .any(|g| wands.covers(self.vcx, self.deps, g, &paths)))
    }

    /// Applying the wand with index `wand` of the call in `block` takes the
    /// predicates of the nodes on its left side that block the call's edges in
    /// the PCG state at the start of the phase, and gives back those of the
    /// nodes on its right side that the edges block. The postcondition, not a
    /// wand, gives back the other nodes that block the edges, such as the
    /// post-state of an argument passed by value.
    fn apply_wand_effects(
        &mut self,
        block: mir::BasicBlock,
        function: FunctionData<'vir>,
        wand: usize,
    ) -> EncodeResult<'vir, Effects<Resource<'vir>>, E> {
        let wands = self
            .deps
            .require_dep::<WandEnc>(WandEncTask { data: function })?;
        let wand_data = &wands.viper_wands()[wand];
        let mut effects = Effects {
            consumes: vec![Resource::Wand(block, wand)],
            ..Effects::default()
        };
        let Some((pcg, _)) = &self.phase.start else {
            return Ok(effects);
        };
        let ctxt = self.pcg_ctxt();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for edge in pcg.borrow_pcg().graph().edges() {
            let BorrowPcgEdgeKind::Coupled(PcgCoupledEdgeKind(FunctionCallOrLoop::FunctionCall(
                call_edge,
            ))) = edge.kind()
            else {
                continue;
            };
            if call_edge.metadata().location().block != block {
                continue;
            }
            for node in edge.blocked_nodes(ctxt) {
                if let PcgNode::LifetimeProjection(node) = node
                    && let Some(node) = local_node(node)
                    && !inputs.contains(&node)
                {
                    inputs.push(node);
                }
            }
            for node in edge.blocked_by_nodes(ctxt) {
                if let PcgNode::LifetimeProjection(node) = node
                    && !outputs.contains(&node)
                {
                    outputs.push(node);
                }
            }
        }
        let rhs = wand_data
            .rhs()
            .iter()
            .map(|&g| g.into())
            .collect::<Vec<_>>();
        for node in outputs {
            if self.covered_by(block, &wands, wand_data.lhs(), node)? {
                effects.consumes.extend(self.top_level(node)?);
            }
        }
        for node in inputs {
            if self.covered_by(block, &wands, &rhs, node)? {
                effects.produces.extend(self.all_positions(node)?);
            }
        }
        Ok(effects)
    }

    /// Applies the wand with index `wand` among those of the call in `block`.
    fn emit_apply_wand(
        &mut self,
        block: mir::BasicBlock,
        function: FunctionData<'vir>,
        wand: usize,
        footprint: Option<&mut Footprint<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        let wands = self
            .deps
            .require_dep::<WandEnc>(WandEncTask { data: function })?;
        let wand_data = &wands.viper_wands()[wand];
        let terminator = self.body[block].terminator.as_ref().unwrap();
        // TODO: key what such wands give back in package scripts.
        if self.package_label.is_some() && wands.gives_back_in_place(self.vcx, self.deps, wand_data)
        {
            return Err(EncodeFullError::unsupported(
                "giving back an `&'a mut T<'a>` argument passed to this call is not supported yet"
                    .to_string(),
                vec![terminator.source_info.span],
            ));
        }
        let mir::TerminatorKind::Call {
            func,
            args,
            destination,
            ..
        } = &terminator.kind
        else {
            unreachable!()
        };
        let (_, caller_substs) = self.get_call_data(func);
        let (_, dest_snap, _, _) = self.encode_place_with_snap((*destination).into())?;
        let wand_args = std::iter::once(Ok(dest_snap))
            .chain(
                args.iter()
                    .map(|operand| self.encode_operand_snap_immediate(&operand.node)),
            )
            .collect::<EncodeResult<'vir, Vec<_>, E>>()?;
        let (label_pre, label_post) = self.call_labels[&block];
        let call_ctx = self.gargs(caller_substs);
        let vcx = self.vcx;
        let result = vcx.mk_local_labelled_old_expr(dest_snap, label_post);
        let arg_snaps = wand_args[1..]
            .iter()
            .map(|&arg| vcx.mk_local_labelled_old_expr(arg, label_pre))
            .collect::<Vec<_>>();
        let before = wands.before_apply(
            vcx, self.deps, wand_data, result, &arg_snaps, label_post, call_ctx,
        )?;
        let after =
            wands.after_apply(vcx, self.deps, wand_data, &arg_snaps, label_pre, call_ctx)?;
        let wand = wands.call_wand(wand_data, &wand_args, label_pre, label_post, call_ctx, self)?;
        self.stmts(before);
        if let Some(wand) = wand {
            if let Some(footprint) = footprint {
                footprint.parts.push(self.vcx.mk_wand_expr(wand));
            }
            self.stmt(self.vcx.mk_apply_stmt(wand));
        }
        self.stmts(after);
        Ok(())
    }

    /// A collapse's consumed places are added by `collapse_effects`.
    fn repack_effects(&self, repack_op: &RepackOp<'vir>) -> Effects<Resource<'vir>> {
        match repack_op {
            RepackOp::Expand(expand) => Effects {
                consumes: vec![Resource::Place(expand.from().into())],
                produces: expand
                    .target_places(self.pcg_ctxt())
                    .into_iter()
                    .map(|place| Resource::Place(place.into()))
                    .collect(),
                ..Effects::default()
            },
            RepackOp::Collapse(collapse) => Effects {
                produces: vec![Resource::Place(collapse.to().into())],
                ..Effects::default()
            },
            _ => Effects::default(),
        }
    }

    fn emit_repack(&mut self, repack_op: &RepackOp<'vir>) -> EncodeResult<'vir, (), E> {
        let (place, guide, fold_or_unfold) = match repack_op {
            RepackOp::Expand(expand) => (expand.from(), expand.guide(), FoldOrUnfold::Unfold),
            RepackOp::Collapse(collapse) => (collapse.to(), collapse.guide(), FoldOrUnfold::Fold),
            _ => unreachable!(),
        };
        let place_enc = self.encode_place(place)?;
        let place_ty = place_enc.ty;
        let place_enc = place_enc.expr.expect_predicate();
        let data = self.ty_use_impure(place_ty.ty);
        if data.specifics.is_opaque() {
            return Err(unsupported_opaque(place_ty.ty, self.current_span()));
        }
        let index = guide.and_then(|guide| self.expansion_index(guide));
        let stmts = match fold_or_unfold {
            FoldOrUnfold::Unfold => {
                data.unfold(place_ty.variant_index, place_enc, index, None, None)
            }
            FoldOrUnfold::Fold => data.fold(place_ty.variant_index, place_enc, index, None, None),
        };
        self.stmts(stmts);
        Ok(())
    }
}

fn expand_effects<'vir>(
    expansion: &BorrowPcgExpansion<'vir>,
    base: MaybeLabelledPlace<'vir>,
    fold_or_unfold: FoldOrUnfold,
) -> Effects<Resource<'vir>> {
    let parts = expansion
        .expansion()
        .into_iter()
        .filter_map(|child| match child {
            PcgNode::Place(part) => Some(Resource::Place(part)),
            PcgNode::LifetimeProjection(_) => None,
        })
        .collect();
    folding_effects(vec![Resource::Place(base)], parts, fold_or_unfold)
}

/// A weaken for a storage end exhales nothing (see `pcg_weaken`).
fn weaken_effects<'vir>(place: Place<'vir>, for_storage_dead: bool) -> Effects<Resource<'vir>> {
    Effects {
        consumes: if for_storage_dead {
            Vec::new()
        } else {
            vec![Resource::Place(place.into())]
        },
        ..Effects::default()
    }
}

fn folding_effects<R>(folded: Vec<R>, parts: Vec<R>, fold_or_unfold: FoldOrUnfold) -> Effects<R> {
    let (consumes, produces) = match fold_or_unfold {
        FoldOrUnfold::Unfold => (folded, parts),
        FoldOrUnfold::Fold => (parts, folded),
    };
    Effects {
        consumes,
        produces,
        ..Effects::default()
    }
}
