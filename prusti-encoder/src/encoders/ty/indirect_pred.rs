use prusti_rustc_interface::{hir::attrs::LangItem, span::DUMMY_SP};
use task_encoder::{EncodeFullError, EncodeFullResult, TaskEncoder, TaskEncoderDependencies};
use vir::{CastType, FunctionIdn, MethodIdn, PredicateIdn};

use crate::encoders::TyUseImpureEnc;

use super::{
    RustTy, RustTyDecomposition,
    data::TySpecifics,
    generics::{
        GArgsTyEnc, GenericParamsEnc, IndirectCastIdn, ParamTypEnc,
        lifetime_position::{
            EnclosureGraph, GeneralizedLifetime, LifetimePosition, LifetimePositionEnc,
        },
        selector::{SelectorArg, SelectorEnc, path_selector},
        r#trait::TraitEnc,
    },
    impure::TyImpureEnc,
    pure::TyPureEnc,
};

pub struct IndirectPredEnc;

#[derive(Debug, Clone, Copy)]
pub struct IndirectPredRef<'vir> {
    pub predicate: PredicateIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap, vir::Sel)>,
    /// `k` extended by `sel`, reading current referents through `p_X_ind(k, T.., sel)`.
    pub extend: FunctionIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap, vir::Sel), vir::Snap>,
    /// `s` with positions in `sel` taken from `t` (other positions collapsed).
    pub graft: FunctionIdn<
        'vir,
        (
            vir::Snap,
            vir::ManyTyVal,
            vir::ManyCSnap,
            vir::Snap,
            vir::Sel,
        ),
        vir::Snap,
    >,
    /// `s` with every reference collapsed.
    pub shallow: FunctionIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap), vir::Snap>,
    /// For arrays, per-element predicate `p_X_elem_ind(i, v, T.., sel)`; `i`
    /// keeps equal elements distinct.
    pub element: Option<ElementPredIdn<'vir>>,
    /// False for abstract predicates (type params, slices, or unimplemented types).
    pub has_body: bool,
    /// For type params, `copy_ind_X`: duplicates the predicate when `Copy`
    /// (no mutable references, hence no permissions).
    pub copy: Option<IndirectCastIdn<'vir>>,
}

pub type ElementPredIdn<'vir> = PredicateIdn<
    'vir,
    (
        vir::CSnap,
        vir::PSnap,
        vir::ManyTyVal,
        vir::ManyCSnap,
        vir::Sel,
    ),
>;

impl<'vir> task_encoder::OutputRefAny for IndirectPredRef<'vir> {}

impl<'vir> IndirectPredRef<'vir> {
    /// `snap` with the positions `sel` holding what extending `key` by them reads
    /// through the predicate on `key`.
    pub fn extend_from(
        &self,
        snap: vir::ExprSnap<'vir>,
        key: vir::ExprSnap<'vir>,
        tys: &'vir [vir::ExprTyVal<'vir>],
        consts: &'vir [vir::ExprCSnap<'vir>],
        sel: vir::ExprSel<'vir>,
    ) -> vir::ExprSnap<'vir> {
        if vir::simplify::syntactic_eq(snap.as_dyn(), key.as_dyn()) {
            self.extend.call()(snap, tys, consts, sel)
        } else {
            let extended = self.extend.call()(key, tys, consts, sel);
            self.graft.call()(snap, tys, consts, extended, sel)
        }
    }
}

/// The positions `[first, end)` of an instantiated type, merged on the
/// snapshot `k`.
pub(crate) struct LifetimePositionBlock<'vir, 'a> {
    pub(crate) graph: &'a EnclosureGraph<'vir>,
    pub(crate) first: LifetimePosition,
    pub(crate) end: LifetimePosition,
    pub(crate) ind: IndirectPredRef<'vir>,
    pub(crate) tys: &'vir [vir::ExprTyVal<'vir>],
    pub(crate) consts: &'vir [vir::ExprCSnap<'vir>],
    pub(crate) k: vir::ExprSnap<'vir>,
}

impl<'vir> LifetimePositionBlock<'vir, '_> {
    fn contains(&self, p: LifetimePosition) -> bool {
        self.first <= p && p < self.end
    }

    /// Positions outermost first.
    pub(crate) fn positions(&self) -> Vec<LifetimePosition> {
        self.graph
            .positions_outermost_first()
            .filter(|&p| self.contains(p))
            .collect()
    }

    /// `k` with the block's enclosing positions of `p` grafted in.
    pub(crate) fn key(&self, p: LifetimePosition) -> vir::ExprSnap<'vir> {
        let ancestors = self
            .graph
            .ancestors(p)
            .iter()
            .copied()
            .filter(|&q| self.contains(q))
            .collect::<Vec<_>>();
        self.fold(&ancestors)
    }

    /// `k` with the block's enclosing positions of `p` taken from `from`.
    pub(crate) fn graft_enclosing(
        &self,
        p: LifetimePosition,
        from: vir::ExprSnap<'vir>,
    ) -> vir::ExprSnap<'vir> {
        let mut snap = self.k;
        for &q in self
            .graph
            .ancestors(p)
            .iter()
            .filter(|&&q| self.contains(q))
        {
            let sel = self.graph.selector(q);
            snap = self.ind.graft.call()(snap, self.tys, self.consts, from, sel);
        }
        snap
    }

    /// Extends `k` through `positions` in order.
    pub(crate) fn fold(&self, positions: &[LifetimePosition]) -> vir::ExprSnap<'vir> {
        let mut snap = self.k;
        for &q in positions {
            let sel = self.graph.selector(q);
            snap = self
                .ind
                .extend_from(snap, self.key(q), self.tys, self.consts, sel);
        }
        snap
    }

    pub(crate) fn predicate(
        &self,
        key: vir::ExprSnap<'vir>,
        sel: vir::ExprSel<'vir>,
    ) -> vir::ExprBool<'vir> {
        let pred = self.ind.predicate;
        let (tys, consts) = (self.tys, self.consts);
        vir::expr! { acc([pred](key, [..[tys]], [..[consts]], sel)) }
    }
}

/// The part of a query `sel` at one own position.
#[derive(Clone, Copy)]
struct Subquery<'vir> {
    lifetime: GeneralizedLifetime<'vir>,
    /// The lifetimes of the own positions enclosing this one.
    enclosing: &'vir [GeneralizedLifetime<'vir>],
    /// Whether the query selects this position, or positions of it for a type parameter.
    guard: vir::ExprBool<'vir>,
    /// For a type parameter, the positions of it that the query selects, where `guard` holds.
    tail: Option<vir::ExprSel<'vir>>,
}

impl<'vir> Subquery<'vir> {
    /// Selector for `p` in `field_ty` under this subquery (whole position for
    /// a lifetime, `tail` for a type param).
    fn in_field<E: TaskEncoder>(
        self,
        field_ty: RustTyDecomposition<'vir>,
        graph: &EnclosureGraph<'vir>,
        p: LifetimePosition,
        deps: &mut TaskEncoderDependencies<'vir, E>,
    ) -> Result<vir::ExprSel<'vir>, EncodeFullError<'vir, E>> {
        path_selector(field_ty, graph.path(p), self.tail, deps)
    }

    fn if_selected(
        self,
        then: vir::ExprSnap<'vir>,
        otherwise: vir::ExprSnap<'vir>,
    ) -> vir::ExprSnap<'vir> {
        vir::with_vcx(|vcx| vcx.mk_ternary_expr(self.guard, then, otherwise))
    }
}

/// A field of a struct or of an enum variant: its type and its reader.
type Field<'vir> = (
    RustTyDecomposition<'vir>,
    vir::AdtDestructor<'vir, vir::CSnap, vir::Snap>,
);

impl IndirectPredEnc {
    fn subqueries<'vir>(
        ty: RustTy<'vir>,
        sel: vir::ExprSel<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<Subquery<'vir>>, EncodeFullError<'vir, Self>> {
        let graph = deps.require_dep::<LifetimePositionEnc>(RustTyDecomposition::identity(ty))?;
        let selector = deps.require_ref::<SelectorEnc>(ty)?;
        let param_all = deps
            .require_ref::<SelectorEnc>(RustTyDecomposition::param())?
            .all;
        vir::with_vcx(|vcx| {
            let all = vcx.mk_eq_expr(sel, (selector.all)());
            // A position's predicate is on its key extended by the positions enclosing it,
            // so their predicates and extensions come first.
            Ok(graph
                .positions_outermost_first()
                .map(|p| {
                    let lifetime = graph.lifetime(p);
                    let enclosing = graph
                        .ancestors(p)
                        .iter()
                        .map(|&q| graph.lifetime(q))
                        .collect::<Vec<_>>();
                    let enclosing = vcx.alloc_slice(&enclosing);
                    // Each own position is a top-level generic arg, selected
                    // structurally independent of instantiation.
                    let arg = selector.args[graph.path(p)[0]];
                    let guard = arg.selects(sel);
                    let guard = vir::expr! { vcx; (all) || (guard) };
                    let tail = match arg {
                        SelectorArg::Type { index, .. } => {
                            Some(vcx.mk_ternary_expr(all, param_all(), index.call()(sel)))
                        }
                        _ => None,
                    };
                    Subquery {
                        lifetime,
                        enclosing,
                        guard,
                        tail,
                    }
                })
                .collect())
        })
    }

    /// Field snapshot for `p`, restricted and extended by `p`'s ancestors in the query.
    fn position_snap<'vir>(
        subqueries: &[Subquery<'vir>],
        subquery: Subquery<'vir>,
        field_ty: RustTyDecomposition<'vir>,
        graph: &EnclosureGraph<'vir>,
        p: LifetimePosition,
        field_snap: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        let mut snap = Self::restricted_snap(subquery, field_ty, graph, p, field_snap, deps)?;
        for &enclosing in graph.ancestors(p) {
            let lifetime = graph.lifetime(enclosing);
            let Some(&outer) = subqueries.iter().find(|s| s.lifetime == lifetime) else {
                continue;
            };
            let key = Self::position_snap(
                subqueries, outer, field_ty, graph, enclosing, field_snap, deps,
            )?;
            let sel = outer.in_field(field_ty, graph, enclosing, deps)?;
            let extended = Self::extend_from(field_ty, snap, key, sel, deps)?;
            snap = outer.if_selected(extended, snap);
        }
        Ok(snap)
    }

    /// `snap` extended by the positions `sel` of `field_ty`, whose permissions are on `key`.
    fn extend_from<'vir>(
        field_ty: RustTyDecomposition<'vir>,
        snap: vir::ExprSnap<'vir>,
        key: vir::ExprSnap<'vir>,
        sel: vir::ExprSel<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        let field_ind = deps.require_ref::<IndirectPredEnc>(field_ty.ty)?;
        let args = deps.require_dep::<GArgsTyEnc>(field_ty.args)?;
        Ok(field_ind.extend_from(snap, key, args.get_ty(), args.get_const(), sel))
    }

    /// If the container may have extended other positions of `field_ty`, resets
    /// `field_snap` to shallow and keeps only `p`'s ancestors (plus `p`'s whole
    /// block for a type param, whose internal enclosure depends on instantiation).
    fn restricted_snap<'vir>(
        subquery: Subquery<'vir>,
        field_ty: RustTyDecomposition<'vir>,
        graph: &EnclosureGraph<'vir>,
        p: LifetimePosition,
        field_snap: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        let spurious = graph.positions().any(|q| {
            subquery.enclosing.contains(&graph.lifetime(q)) && !graph.ancestors(p).contains(&q)
        });
        if !spurious {
            return Ok(field_snap);
        }
        let field_ind = deps.require_ref::<IndirectPredEnc>(field_ty.ty)?;
        let args = deps.require_dep::<GArgsTyEnc>(field_ty.args)?;
        let mut keep = graph
            .ancestors(p)
            .iter()
            .map(|&q| graph.selector(q))
            .collect::<Vec<_>>();
        if let GeneralizedLifetime::RegionsIn(_) = graph.lifetime(p) {
            keep.push(graph.selector(p));
        }
        let mut snap = field_ind.shallow.call()(field_snap, args.get_ty(), args.get_const());
        for sel in keep {
            snap = field_ind.graft.call()(snap, args.get_ty(), args.get_const(), field_snap, sel);
        }
        Ok(snap)
    }

    /// `s_field` with `subquery`'s positions in `field_ty` grafted from `t_field`.
    fn field_graft<'vir>(
        subquery: Subquery<'vir>,
        field_ty: RustTyDecomposition<'vir>,
        s_field: vir::ExprSnap<'vir>,
        t_field: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        let graph = deps.require_dep::<LifetimePositionEnc>(field_ty)?;
        if graph
            .positions()
            .all(|p| graph.lifetime(p) != subquery.lifetime)
        {
            return Ok(s_field);
        }
        let graft = deps.require_ref::<IndirectPredEnc>(field_ty.ty)?.graft;
        let args = deps.require_dep::<GArgsTyEnc>(field_ty.args)?;
        let mut snap = s_field;
        for p in graph.positions() {
            if graph.lifetime(p) != subquery.lifetime {
                continue;
            }
            let sel = subquery.in_field(field_ty, &graph, p, deps)?;
            let grafted = graft.call()(snap, args.get_ty(), args.get_const(), t_field, sel);
            snap = subquery.if_selected(grafted, snap);
        }
        Ok(snap)
    }

    fn fields_graft<'vir>(
        subqueries: &[Subquery<'vir>],
        fields: &[Field<'vir>],
        s: vir::ExprSnap<'vir>,
        t: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<vir::ExprSnap<'vir>>, EncodeFullError<'vir, Self>> {
        let mut field_snaps = Vec::new();
        for &(field_ty, read) in fields {
            let mut field_snap = read.call()(s.downcast_ty());
            let t_field = read.call()(t.downcast_ty());
            for &subquery in subqueries {
                field_snap = Self::field_graft(subquery, field_ty, field_snap, t_field, deps)?;
            }
            field_snaps.push(field_snap);
        }
        Ok(field_snaps)
    }

    fn fields_shallow<'vir>(
        fields: &[Field<'vir>],
        s: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<vir::ExprSnap<'vir>>, EncodeFullError<'vir, Self>> {
        let mut field_snaps = Vec::new();
        for &(field_ty, read) in fields {
            let field_snap = read.call()(s.downcast_ty());
            field_snaps.push(Self::field_shallow(field_ty, field_snap, deps)?);
        }
        Ok(field_snaps)
    }

    fn field_shallow<'vir>(
        field_ty: RustTyDecomposition<'vir>,
        field_snap: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        if deps
            .require_dep::<LifetimePositionEnc>(field_ty)?
            .is_empty()
        {
            return Ok(field_snap);
        }
        let shallow = deps.require_ref::<IndirectPredEnc>(field_ty.ty)?.shallow;
        let args = deps.require_dep::<GArgsTyEnc>(field_ty.args)?;
        Ok(shallow.call()(field_snap, args.get_ty(), args.get_const()))
    }

    fn field_preds<'vir>(
        subqueries: &[Subquery<'vir>],
        subquery: Subquery<'vir>,
        field_ty: RustTyDecomposition<'vir>,
        field_snap: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<vir::ExprBool<'vir>>, EncodeFullError<'vir, Self>> {
        let graph = deps.require_dep::<LifetimePositionEnc>(field_ty)?;
        let mut preds = Vec::new();
        for p in graph.positions_outermost_first() {
            if graph.lifetime(p) != subquery.lifetime {
                continue;
            }
            let pred = deps.require_ref::<IndirectPredEnc>(field_ty.ty)?.predicate;
            let args = deps.require_dep::<GArgsTyEnc>(field_ty.args)?;
            let snap =
                Self::position_snap(subqueries, subquery, field_ty, &graph, p, field_snap, deps)?;
            let sel = subquery.in_field(field_ty, &graph, p, deps)?;
            preds.push(vir::expr! {
                acc([pred](snap, [..[args.get_ty()]], [..[args.get_const()]], sel))
            });
        }
        Ok(preds)
    }

    /// Extends `field_snap` for `subquery` using the predicates held on `field_pred`.
    fn field_extend<'vir>(
        subqueries: &[Subquery<'vir>],
        subquery: Subquery<'vir>,
        field_ty: RustTyDecomposition<'vir>,
        field_snap: vir::ExprSnap<'vir>,
        field_pred: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<vir::ExprSnap<'vir>, EncodeFullError<'vir, Self>> {
        let graph = deps.require_dep::<LifetimePositionEnc>(field_ty)?;
        if graph
            .positions()
            .all(|p| graph.lifetime(p) != subquery.lifetime)
        {
            return Ok(field_snap);
        }
        let mut snap = field_snap;
        for p in graph.positions_outermost_first() {
            if graph.lifetime(p) != subquery.lifetime {
                continue;
            }
            let key =
                Self::position_snap(subqueries, subquery, field_ty, &graph, p, field_pred, deps)?;
            let sel = subquery.in_field(field_ty, &graph, p, deps)?;
            let extended = Self::extend_from(field_ty, snap, key, sel, deps)?;
            snap = subquery.if_selected(extended, snap);
        }
        Ok(snap)
    }

    fn fields_preds<'vir>(
        subqueries: &[Subquery<'vir>],
        subquery: Subquery<'vir>,
        fields: &[Field<'vir>],
        k: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<vir::ExprBool<'vir>>, EncodeFullError<'vir, Self>> {
        let mut preds = Vec::new();
        for &(field_ty, read) in fields {
            let field_snap = read.call()(k.downcast_ty());
            preds.extend(Self::field_preds(
                subqueries, subquery, field_ty, field_snap, deps,
            )?);
        }
        Ok(preds)
    }

    fn fields_extend<'vir>(
        subqueries: &[Subquery<'vir>],
        fields: &[Field<'vir>],
        k: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<Vec<vir::ExprSnap<'vir>>, EncodeFullError<'vir, Self>> {
        let mut field_snaps = Vec::new();
        for &(field_ty, read) in fields {
            let field_pred = read.call()(k.downcast_ty());
            let mut field_snap = field_pred;
            for &subquery in subqueries {
                field_snap = Self::field_extend(
                    subqueries, subquery, field_ty, field_snap, field_pred, deps,
                )?;
            }
            field_snaps.push(field_snap);
        }
        Ok(field_snaps)
    }
}

/// Declarations of `graft` and `shallow` for a type.
#[derive(Clone, Copy)]
pub enum GraftShallowDecls<'vir> {
    /// Functions with bodies (or abstract with element-wise postconditions for arrays).
    Functions(
        vir::Function<'vir>,
        vir::Function<'vir>,
        Option<vir::Domain<'vir>>,
    ),
    /// Heap-independent domain functions and axioms (for type parameters).
    Domain(vir::Domain<'vir>),
}

impl IndirectPredEnc {
    /// Domain for a type param's abstract, heap-independent `graft` and `shallow`
    /// (typed to the param so results can cast back; grafting preserves `shallow`).
    fn param_graft_shallow<'vir>(
        task_key: &RustTy<'vir>,
        graft: FunctionIdn<
            'vir,
            (
                vir::Snap,
                vir::ManyTyVal,
                vir::ManyCSnap,
                vir::Snap,
                vir::Sel,
            ),
            vir::Snap,
        >,
        shallow: FunctionIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap), vir::Snap>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> Result<GraftShallowDecls<'vir>, EncodeFullError<'vir, Self>> {
        let params = deps.require_dep::<GenericParamsEnc>(task_key.params)?;
        let snapshot = deps.require_dep::<TyPureEnc>(*task_key)?.data.snapshot;
        let selector = deps.require_ref::<SelectorEnc>(*task_key)?;
        let typ = deps.require_dep::<ParamTypEnc>(())?.typ;
        vir::with_vcx(|vcx| {
            let s_decl = vcx.mk_local_decl("s", snapshot);
            let t_decl = vcx.mk_local_decl("t", snapshot);
            let sel_decl = vcx.mk_local_decl("sel", selector.ty);
            let s: vir::ExprSnap<'vir> = vcx.mk_local_ex(s_decl);
            let t: vir::ExprSnap<'vir> = vcx.mk_local_ex(t_decl);
            let sel = vcx.mk_local_ex(sel_decl);
            let (tys, consts) = (params.ty_exprs(), params.const_exprs());
            let param = tys[0];
            let grafted = graft.call()(s, tys, consts, t, sel);
            let shallow_s = shallow.call()(s, tys, consts);
            let shallow_grafted = shallow.call()(grafted, tys, consts);
            let grafted_typ = vcx.mk_eq_expr(typ(grafted.downcast_ty()), param);
            let shallow_typ = vcx.mk_eq_expr(typ(shallow_s.downcast_ty()), param);
            let graft_facts = vir::expr! { vcx;
                forall [s_decl], ..[params.ty_decls()], ..[params.const_decls()],
                    [t_decl], [sel_decl]
                    :: { [grafted] }
                    [grafted_typ]
            };
            let shallow_facts = vir::expr! { vcx;
                forall [s_decl], ..[params.ty_decls()], ..[params.const_decls()]
                    :: { [shallow_s] }
                    [shallow_typ]
            };
            let shallow_graft = vir::expr! { vcx;
                forall [s_decl], ..[params.ty_decls()], ..[params.const_decls()],
                    [t_decl], [sel_decl]
                    :: { [shallow_grafted] }
                    ([shallow_grafted]) == ([shallow_s])
            };
            let name = task_key.name();
            Ok(GraftShallowDecls::Domain(vcx.mk_domain(
                vir::vir_format_identifier!(vcx, "Indirect_{name}"),
                &[],
                vcx.alloc_slice(&[
                    vcx.mk_domain_axiom(
                        vir::vir_format_identifier!(vcx, "graft_{name}_facts"),
                        graft_facts,
                    ),
                    vcx.mk_domain_axiom(
                        vir::vir_format_identifier!(vcx, "shallow_{name}_facts"),
                        shallow_facts,
                    ),
                    vcx.mk_domain_axiom(
                        vir::vir_format_identifier!(vcx, "shallow_graft_{name}"),
                        shallow_graft,
                    ),
                ]),
                vcx.alloc_slice(&[
                    vcx.mk_domain_function(graft, false, None),
                    vcx.mk_domain_function(shallow, false, None),
                ]),
                None,
            )))
        })
    }
}

impl TaskEncoder for IndirectPredEnc {
    task_encoder::encoder_cache!(IndirectPredEnc);
    const ENCODER_NAME: &'static str = "indirect predicate encoder";

    type TaskDescription<'vir> = RustTy<'vir>;

    type OutputRef<'vir> = IndirectPredRef<'vir>;
    type OutputFullLocal<'vir> = (
        vir::Predicate<'vir>,
        vir::Function<'vir>,
        GraftShallowDecls<'vir>,
        Option<vir::Predicate<'vir>>,
        Option<vir::Method<'vir>>,
    );

    fn task_to_key<'vir>(task: &Self::TaskDescription<'vir>) -> Self::TaskKey<'vir> {
        *task
    }

    fn do_encode_full<'vir>(
        task_key: &Self::TaskKey<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> EncodeFullResult<'vir, Self> {
        let pure = deps.require_dep::<TyPureEnc>(*task_key)?;
        let params = deps.require_dep::<GenericParamsEnc>(task_key.params)?;
        let selector = deps.require_ref::<SelectorEnc>(*task_key)?;
        let ty = task_key.zip(pure);
        vir::with_vcx(|vcx| {
            let snapshot = pure.data.snapshot;
            let predicate = PredicateIdn::new(
                vir::ViperIdent::new(vir::vir_format!(vcx, "p_{}_ind", task_key.name())),
                (snapshot, params.ty_args(), params.const_args(), selector.ty),
            );
            let extend = FunctionIdn::new(
                vir::ViperIdent::new(vir::vir_format!(vcx, "extend_{}", task_key.name())),
                (snapshot, params.ty_args(), params.const_args(), selector.ty),
                snapshot,
            );
            let graft = FunctionIdn::new(
                vir::ViperIdent::new(vir::vir_format!(vcx, "graft_{}", task_key.name())),
                (
                    snapshot,
                    params.ty_args(),
                    params.const_args(),
                    snapshot,
                    selector.ty,
                ),
                snapshot,
            );
            let shallow = FunctionIdn::new(
                vir::ViperIdent::new(vir::vir_format!(vcx, "shallow_{}", task_key.name())),
                (snapshot, params.ty_args(), params.const_args()),
                snapshot,
            );
            let usize_ty = RustTyDecomposition::from_prim_ty(vcx.tcx().types.usize).ty;
            let usize_enc = deps.require_dep::<TyPureEnc>(usize_ty)?;
            let usize_snap = usize_enc.snapshot.downcast_ty();
            let element = match &ty.specifics {
                TySpecifics::ArrayLike(data) if !data.slice => Some(PredicateIdn::new(
                    vir::ViperIdent::new(vir::vir_format!(vcx, "p_{}_elem_ind", task_key.name())),
                    (
                        usize_snap,
                        vir::TYPE_PSNAP,
                        params.ty_args(),
                        params.const_args(),
                        selector.ty,
                    ),
                )),
                _ => None,
            };
            let positionless = !ty.specifics.is_param()
                && deps
                    .require_dep::<LifetimePositionEnc>(RustTyDecomposition::identity(task_key))?
                    .is_empty();
            let has_body = positionless
                || match &ty.specifics {
                    TySpecifics::StructLike(_)
                    | TySpecifics::EnumLike(_)
                    | TySpecifics::MutRef(_)
                    | TySpecifics::ImmRef(_)
                    | TySpecifics::Raw(_) => true,
                    TySpecifics::ArrayLike(data) => !data.slice,
                    _ => false,
                };
            let copy = ty.specifics.is_param().then(|| {
                MethodIdn::new(
                    vir::ViperIdent::new(vir::vir_format!(vcx, "copy_ind_{}", task_key.name())),
                    (snapshot, params.ty_args(), params.const_args(), selector.ty),
                )
            });
            deps.emit_output_ref(
                *task_key,
                IndirectPredRef {
                    predicate,
                    extend,
                    graft,
                    shallow,
                    element,
                    has_body,
                    copy,
                },
            )?;

            let k_decl = vcx.mk_local_decl("k", snapshot);
            let sel_decl = vcx.mk_local_decl("sel", selector.ty);
            let k: vir::ExprSnap<'vir> = vcx.mk_local_ex(k_decl);
            let sel = vcx.mk_local_ex(sel_decl);
            let s_decl = vcx.mk_local_decl("s", snapshot);
            let t_decl = vcx.mk_local_decl("t", snapshot);
            let s: vir::ExprSnap<'vir> = vcx.mk_local_ex(s_decl);
            let t: vir::ExprSnap<'vir> = vcx.mk_local_ex(t_decl);
            // Element-wise postconditions for array extend/graft/shallow.
            let mut array_posts = (Vec::new(), Vec::new(), Vec::new());
            let mut array_axioms = Vec::new();
            let mut element_decl = None;

            let (body, extend_body, graft_body, shallow_body) = match &ty.specifics {
                TySpecifics::StructLike(data) => {
                    let subqueries = Self::subqueries(task_key, sel, deps)?;
                    let fields = data
                        .fields
                        .iter()
                        .map(|(field, pure_field)| {
                            (field.decompose(task_key.params), pure_field.read)
                        })
                        .collect::<Vec<_>>();
                    let mut conjuncts = Vec::new();
                    for &subquery in &subqueries {
                        let preds = Self::fields_preds(&subqueries, subquery, &fields, k, deps)?;
                        if !preds.is_empty() {
                            let guard = subquery.guard;
                            let preds = vcx.mk_conj(&preds);
                            conjuncts.push(vir::expr! { vcx; (guard) ==> (preds) });
                        }
                    }
                    let cons = data.data.1.field_snaps_to_snap;
                    let field_snaps = Self::fields_extend(&subqueries, &fields, k, deps)?;
                    let extend_body = cons.call()(&field_snaps).upcast_ty();
                    let field_snaps = Self::fields_graft(&subqueries, &fields, s, t, deps)?;
                    let graft_body = cons.call()(&field_snaps).upcast_ty();
                    let field_snaps = Self::fields_shallow(&fields, s, deps)?;
                    let shallow_body = cons.call()(&field_snaps).upcast_ty();
                    (
                        Some(vcx.mk_conj(&conjuncts)),
                        Some(extend_body),
                        Some(graft_body),
                        Some(shallow_body),
                    )
                }
                TySpecifics::EnumLike(data) => {
                    let subqueries = Self::subqueries(task_key, sel, deps)?;
                    let discr = data.data.1.snap_to_discr_snap;
                    let mut variants = Vec::new();
                    for variant in &data.variants {
                        let fields = variant
                            .inner
                            .fields
                            .iter()
                            .map(|(field, pure_field)| {
                                (field.decompose(task_key.params), pure_field.read)
                            })
                            .collect::<Vec<_>>();
                        let mut has_positions = false;
                        for &(field_ty, _) in &fields {
                            has_positions |= !deps
                                .require_dep::<LifetimePositionEnc>(field_ty)?
                                .is_empty();
                        }
                        if has_positions {
                            let cons = variant.inner.data.1.field_snaps_to_snap;
                            variants.push((variant.data.1.discr, fields, cons));
                        }
                    }
                    let mut conjuncts = Vec::new();
                    for &subquery in &subqueries {
                        let mut preds = Vec::new();
                        for (variant_discr, fields, _) in &variants {
                            let variant_preds =
                                Self::fields_preds(&subqueries, subquery, fields, k, deps)?;
                            if !variant_preds.is_empty() {
                                let in_variant =
                                    vcx.mk_eq_expr(discr.call()(k.downcast_ty()), *variant_discr);
                                let variant_preds = vcx.mk_conj(&variant_preds);
                                preds.push(vir::expr! { vcx; (in_variant) ==> (variant_preds) });
                            }
                        }
                        if !preds.is_empty() {
                            let guard = subquery.guard;
                            let preds = vcx.mk_conj(&preds);
                            conjuncts.push(vir::expr! { vcx; (guard) ==> (preds) });
                        }
                    }
                    let mut extend_body = k;
                    for (variant_discr, fields, cons) in variants.iter().rev() {
                        let field_snaps = Self::fields_extend(&subqueries, fields, k, deps)?;
                        let extended: vir::ExprSnap<'vir> = cons.call()(&field_snaps).upcast_ty();
                        let in_variant =
                            vcx.mk_eq_expr(discr.call()(k.downcast_ty()), *variant_discr);
                        extend_body = vir::expr! { vcx;
                            (in_variant) ? (extended) : (extend_body)
                        };
                    }
                    // Only graft matching variants; leave `s` unchanged otherwise.
                    let mut graft_body = s;
                    for (variant_discr, fields, cons) in variants.iter().rev() {
                        let field_snaps = Self::fields_graft(&subqueries, fields, s, t, deps)?;
                        let grafted: vir::ExprSnap<'vir> = cons.call()(&field_snaps).upcast_ty();
                        let s_in_variant =
                            vcx.mk_eq_expr(discr.call()(s.downcast_ty()), *variant_discr);
                        let t_in_variant =
                            vcx.mk_eq_expr(discr.call()(t.downcast_ty()), *variant_discr);
                        graft_body = vir::expr! { vcx;
                            ((s_in_variant) && (t_in_variant)) ? (grafted) : (graft_body)
                        };
                    }
                    let mut shallow_body = s;
                    for (variant_discr, fields, cons) in variants.iter().rev() {
                        let field_snaps = Self::fields_shallow(fields, s, deps)?;
                        let collapsed: vir::ExprSnap<'vir> = cons.call()(&field_snaps).upcast_ty();
                        let in_variant =
                            vcx.mk_eq_expr(discr.call()(s.downcast_ty()), *variant_discr);
                        shallow_body = vir::expr! { vcx;
                            (in_variant) ? (collapsed) : (shallow_body)
                        };
                    }
                    (
                        Some(vcx.mk_conj(&conjuncts)),
                        Some(extend_body),
                        Some(graft_body),
                        Some(shallow_body),
                    )
                }
                TySpecifics::MutRef((data, pure_data)) => {
                    let referent_ty = data.referent.decompose(task_key.params);
                    let referent = deps.require_dep::<TyUseImpureEnc>(referent_ty)?;
                    let addr = pure_data.deref_access.call()(k.downcast_ty());
                    let referent_pred = referent.ref_to_pred(vcx, addr, None);
                    let subqueries = Self::subqueries(task_key, sel, deps)?;
                    // With 'a in the query, the referent's snapshot is read from the heap,
                    // otherwise it is the stored one.
                    let in_query = subqueries
                        .iter()
                        .find(|subquery| {
                            matches!(subquery.lifetime, GeneralizedLifetime::Region(_))
                        })
                        .unwrap()
                        .guard;
                    let current_snap = referent.ref_to_snap(addr);
                    let stored_snap: vir::ExprSnap<'vir> =
                        pure_data.value_access.call()(k.downcast_ty()).upcast_ty();
                    let referent_snap = vir::expr! { vcx;
                        (in_query) ? (current_snap) : (stored_snap)
                    };
                    let mut conjuncts = Vec::new();
                    for &subquery in &subqueries {
                        let mut preds = Vec::new();
                        if matches!(subquery.lifetime, GeneralizedLifetime::Region(_)) {
                            preds.push(referent_pred);
                        }
                        preds.extend(Self::field_preds(
                            &subqueries,
                            subquery,
                            referent_ty,
                            referent_snap,
                            deps,
                        )?);
                        if !preds.is_empty() {
                            let guard = subquery.guard;
                            let preds = vcx.mk_conj(&preds);
                            conjuncts.push(vir::expr! { vcx; (guard) ==> (preds) });
                        }
                    }
                    let mut value = referent_snap;
                    for &subquery in &subqueries {
                        value = Self::field_extend(
                            &subqueries,
                            subquery,
                            referent_ty,
                            value,
                            referent_snap,
                            deps,
                        )?;
                    }
                    let metadata = pure_data.metadata_access.call()(k.downcast_ty());
                    let extend_body =
                        pure_data.prim_to_snap.call()(addr, metadata, value.downcast_ty());
                    // Start from shallow `t` when `'a` is selected so non-selected positions
                    // behind `'a` collapse even if `t` had extended them.
                    let s_addr = pure_data.deref_access.call()(s.downcast_ty());
                    let s_metadata = pure_data.metadata_access.call()(s.downcast_ty());
                    let s_value: vir::ExprSnap<'vir> =
                        pure_data.value_access.call()(s.downcast_ty()).upcast_ty();
                    let t_value: vir::ExprSnap<'vir> =
                        pure_data.value_access.call()(t.downcast_ty()).upcast_ty();
                    let t_shallow = Self::field_shallow(referent_ty, t_value, deps)?;
                    let mut value = vir::expr! { vcx; (in_query) ? (t_shallow) : (s_value) };
                    for &subquery in &subqueries {
                        value = Self::field_graft(subquery, referent_ty, value, t_value, deps)?;
                    }
                    let graft_body =
                        pure_data.prim_to_snap.call()(s_addr, s_metadata, value.downcast_ty());
                    // Reset, the reference has the snapshot its direct predicate gives it.
                    let arbitrary_value = deps
                        .require_dep::<TyImpureEnc>(*task_key)?
                        .expect_mutref()
                        .arbitrary_value;
                    let shallow_body = arbitrary_value(
                        s_addr,
                        s_metadata,
                        params.ty_exprs(),
                        params.const_exprs(),
                    );
                    (
                        Some(vcx.mk_conj(&conjuncts)),
                        Some(extend_body.upcast_ty()),
                        Some(graft_body.upcast_ty()),
                        Some(shallow_body.upcast_ty()),
                    )
                }
                // Arrays quantify over elements by index; extend/graft/shallow are abstract
                // with element-wise postconditions.
                TySpecifics::ArrayLike(data) if !data.slice => {
                    let element = element.unwrap();
                    let index_access = data.data.1.index_access;
                    let index =
                        |a: vir::ExprSnap<'vir>, i: vir::ExprCSnap<'vir>| -> vir::ExprSnap<'vir> {
                            index_access.call()(a.downcast_ty(), i).upcast_ty()
                        };
                    let element_ty = data.data.0.decompose(task_key.params);
                    let usize_prim = usize_enc.expect_primitive();
                    let len: vir::ExprInt<'vir> = usize_prim
                        .snap_to_prim(params.const_exprs()[0])
                        .downcast_ty();
                    let subqueries = Self::subqueries(task_key, sel, deps)?;
                    let i_decl = vcx.mk_local_decl("i", usize_snap);
                    let i: vir::ExprCSnap<'vir> = vcx.mk_local_ex(i_decl);
                    let i_value: vir::ExprInt<'vir> = usize_prim.snap_to_prim(i).downcast_ty();
                    let in_range = vir::expr! { vcx; (i_value) < (len) };
                    let element_pred = |v: vir::ExprSnap<'vir>| {
                        vcx.mk_predicate_app_expr(element(
                            i,
                            v.downcast_ty(),
                            params.ty_exprs(),
                            params.const_exprs(),
                            sel,
                        )(None))
                    };
                    let forall = |trigger: vir::ExprSnap<'vir>, body: vir::ExprBool<'vir>| {
                        vcx.mk_forall_expr(
                            vcx.alloc_slice(&[i_decl]),
                            vcx.alloc_slice(&[vcx.mk_trigger(&[trigger])]),
                            vir::expr! { vcx; (in_range) ==> (body) },
                        )
                    };

                    let v_decl = vcx.mk_local_decl("v", vir::TYPE_PSNAP);
                    let v: vir::ExprSnap<'vir> = vcx.mk_local_ex(v_decl).upcast_ty();
                    let mut conjuncts = Vec::new();
                    for &subquery in &subqueries {
                        let preds = Self::field_preds(&subqueries, subquery, element_ty, v, deps)?;
                        if !preds.is_empty() {
                            let guard = subquery.guard;
                            let preds = vcx.mk_conj(&preds);
                            conjuncts.push(vir::expr! { vcx; (guard) ==> (preds) });
                        }
                    }
                    element_decl = Some(vcx.mk_predicate(
                        element,
                        (
                            i_decl,
                            v_decl,
                            params.ty_decls(),
                            params.const_decls(),
                            sel_decl,
                        ),
                        Some(vcx.mk_conj(&conjuncts)),
                    ));
                    let k_i = index(k, i);
                    let body = forall(k_i, element_pred(k_i));

                    let result = vcx.mk_result(snapshot);
                    let result_i = index(result, i);
                    let mut extended = k_i;
                    for &subquery in &subqueries {
                        extended = Self::field_extend(
                            &subqueries,
                            subquery,
                            element_ty,
                            extended,
                            k_i,
                            deps,
                        )?;
                    }
                    let array_pred =
                        predicate(k, params.ty_exprs(), params.const_exprs(), sel)(None);
                    let element_pred = element(
                        i,
                        k_i.downcast_ty(),
                        params.ty_exprs(),
                        params.const_exprs(),
                        sel,
                    )(None);
                    let extended = vcx.mk_unfolding_expr(
                        array_pred,
                        vcx.mk_unfolding_expr(element_pred, extended),
                    );
                    array_posts
                        .0
                        .push(forall(result_i, vcx.mk_eq_expr(result_i, extended)));

                    let (s_i, t_i) = (index(s, i), index(t, i));
                    let mut grafted = s_i;
                    for &subquery in &subqueries {
                        grafted = Self::field_graft(subquery, element_ty, grafted, t_i, deps)?;
                    }
                    array_posts
                        .1
                        .push(forall(result_i, vcx.mk_eq_expr(result_i, grafted)));

                    let collapsed = Self::field_shallow(element_ty, s_i, deps)?;
                    array_posts
                        .2
                        .push(forall(result_i, vcx.mk_eq_expr(result_i, collapsed)));
                    // Commutes `shallow` with element updates so array equality follows
                    // directly rather than only element by element.
                    let update = data.data.1.update;
                    let a_decl = vcx.mk_local_decl("a", snapshot);
                    let a: vir::ExprSnap<'vir> = vcx.mk_local_ex(a_decl);
                    let updated = update.call()(a.downcast_ty(), i, v.downcast_ty()).upcast_ty();
                    let shallow_updated =
                        shallow.call()(updated, params.ty_exprs(), params.const_exprs());
                    let shallow_a = shallow.call()(a, params.ty_exprs(), params.const_exprs());
                    let shallow_v = Self::field_shallow(element_ty, v, deps)?;
                    let updated_shallow =
                        update.call()(shallow_a.downcast_ty(), i, shallow_v.downcast_ty());
                    array_axioms.push(vcx.mk_domain_axiom(
                        vir::vir_format_identifier!(vcx, "shallow_update_{}", task_key.name()),
                        vir::expr! { vcx;
                            forall [a_decl], [i_decl], [v_decl], ..[params.ty_decls()],
                                ..[params.const_decls()]
                                :: { [shallow_updated] }
                                ([shallow_updated]) == ([updated_shallow.upcast_ty()])
                        },
                    ));
                    (Some(body), None, None, None)
                }
                // Types without lifetime positions get trivial `true` bodies so they can
                // be folded anywhere.
                TySpecifics::ImmRef(_) | TySpecifics::Raw(_) => {
                    (Some(vcx.mk_bool::<true>()), Some(k), Some(s), Some(s))
                }
                _ if positionless => (Some(vcx.mk_bool::<true>()), Some(k), Some(s), Some(s)),
                // TODO: the remaining types.
                _ => (None, None, None, None),
            };

            debug_assert_eq!(body.is_some(), has_body);
            let predicate_decl = vcx.mk_predicate(
                predicate,
                (k_decl, params.ty_decls(), params.const_decls(), sel_decl),
                body,
            );
            let copy_decl = match copy {
                Some(copy) => {
                    let copy_trait = vcx.tcx().require_lang_item(LangItem::Copy, DUMMY_SP);
                    let is_copy = deps.require_ref::<TraitEnc>(copy_trait)?.impl_fun;
                    let is_copy = is_copy(params.ty_exprs(), params.const_exprs());
                    let pred = vir::expr! { vcx;
                        acc([predicate](
                            k,
                            [..[params.ty_exprs()]],
                            [..[params.const_exprs()]],
                            sel
                        ))
                    };
                    Some(vcx.mk_method(
                        copy,
                        (k_decl, params.ty_decls(), params.const_decls(), sel_decl),
                        &[],
                        vcx.alloc_slice(&[is_copy]),
                        vcx.alloc_slice(&[pred]),
                        None,
                    ))
                }
                None => None,
            };

            let pre = vir::expr! { vcx;
                acc([predicate](
                    k,
                    [..[params.ty_exprs()]],
                    [..[params.const_exprs()]],
                    sel
                ))
            };
            let extend_body = extend_body.map(|extend_body| {
                vir::expr! { vcx;
                    unfolding ([predicate](
                        k,
                        [..[params.ty_exprs()]],
                        [..[params.const_exprs()]],
                        sel
                    )) in (extend_body)
                }
            });
            // Type params keep extend/graft/shallow abstract; these postconditions
            // type the result as the param and record the round-trip facts needed when
            // casting or inspecting enclosing field snapshots.
            let param_typ = if ty.specifics.is_param() {
                let typ = deps.require_dep::<ParamTypEnc>(())?.typ;
                let result = vcx.mk_result(vir::TYPE_PSNAP);
                Some(vcx.mk_eq_expr(typ(result), params.ty_exprs()[0]))
            } else {
                None
            };
            let mut extend_posts = array_posts.0;
            extend_posts.extend(param_typ);
            if ty.specifics.is_param() {
                let result = vcx.mk_result(snapshot);
                let grafted = graft.call()(k, params.ty_exprs(), params.const_exprs(), result, sel);
                extend_posts.push(vcx.mk_eq_expr(grafted, result));
                let shallow_result =
                    shallow.call()(result, params.ty_exprs(), params.const_exprs());
                let shallow_key = shallow.call()(k, params.ty_exprs(), params.const_exprs());
                extend_posts.push(vcx.mk_eq_expr(shallow_result, shallow_key));
            }
            let extend_decl = vcx.mk_function(
                extend,
                (k_decl, params.ty_decls(), params.const_decls(), sel_decl),
                vcx.alloc_slice(&[pre]),
                vcx.alloc_slice(&extend_posts),
                None,
                extend_body,
            );

            let graft_shallow = if ty.specifics.is_param() {
                Self::param_graft_shallow(task_key, graft, shallow, deps)?
            } else {
                let graft_decl = vcx.mk_function(
                    graft,
                    (
                        s_decl,
                        params.ty_decls(),
                        params.const_decls(),
                        t_decl,
                        sel_decl,
                    ),
                    &[],
                    vcx.alloc_slice(&array_posts.1),
                    None,
                    graft_body,
                );
                let shallow_decl = vcx.mk_function(
                    shallow,
                    (s_decl, params.ty_decls(), params.const_decls()),
                    &[],
                    vcx.alloc_slice(&array_posts.2),
                    None,
                    shallow_body,
                );
                let axioms = (!array_axioms.is_empty()).then(|| {
                    vcx.mk_domain(
                        vir::vir_format_identifier!(vcx, "Indirect_{}", task_key.name()),
                        &[],
                        vcx.alloc_slice(&array_axioms),
                        &[],
                        None,
                    )
                });
                GraftShallowDecls::Functions(graft_decl, shallow_decl, axioms)
            };

            Ok((
                (
                    predicate_decl,
                    extend_decl,
                    graft_shallow,
                    element_decl,
                    copy_decl,
                ),
                (),
            ))
        })
    }

    fn emit_outputs<'vir>(program: &mut task_encoder::Program<'vir>) {
        for (predicate, extend, graft_shallow, element, copy) in Self::all_outputs_local(program) {
            program.add_predicate(predicate);
            if let Some(element) = element {
                program.add_predicate(element);
            }
            program.add_function(extend);
            match graft_shallow {
                GraftShallowDecls::Functions(graft, shallow, axioms) => {
                    program.add_function(graft);
                    program.add_function(shallow);
                    if let Some(axioms) = axioms {
                        program.add_domain(axioms);
                    }
                }
                GraftShallowDecls::Domain(domain) => program.add_domain(domain),
            }
            if let Some(copy) = copy {
                program.add_method(copy);
            }
        }
    }
}
