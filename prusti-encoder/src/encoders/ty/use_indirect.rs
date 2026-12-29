use pcg::borrow_pcg::{GeneralizedLifetime as PcgLifetime, region_projection::PcgRegion};
use task_encoder::{EncodeFullError, TaskEncoder, TaskEncoderDependencies};
use vir::CastType;

use crate::encoders::Pure;

use super::{
    RustTyDecomposition, RustTyNormalized,
    generics::{
        GArgsCastEnc, GArgsTyEnc, IndirectCastersEnc, TyExprEnc,
        lifetime_position::{
            EnclosureGraph, GeneralizedLifetime, LifetimePosition, LifetimePositionEnc,
        },
        lifetime_selector::LifetimeSelectorEnc,
    },
    indirect_pred::{IndirectPredEnc, IndirectPredRef},
};

/// Maps a type's PCG lifetime projection nodes (for a region or `RegionsIn(T)`)
/// to their Viper indirect predicates (`p_T_ind`), keys, and deep snapshots --
/// one `p_T_ind` per position where the lifetime occurs in the type.
#[derive(Debug, Clone)]
pub struct TyUseIndirect<'vir> {
    ty: RustTyDecomposition<'vir>,
    graph: EnclosureGraph<'vir>,
    ind: IndirectPredRef<'vir>,
    tys: &'vir [vir::ExprTyVal<'vir>],
    consts: &'vir [vir::ExprCSnap<'vir>],
}

impl<'vir> TyUseIndirect<'vir> {
    pub fn new<E: TaskEncoder>(
        ty: RustTyDecomposition<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, E>,
    ) -> Result<Self, EncodeFullError<'vir, E>> {
        let args = deps.require_dep::<GArgsTyEnc>(ty.args)?;
        let graph = deps.require_dep::<LifetimePositionEnc>(ty)?;
        Ok(Self {
            ty,
            graph,
            ind: deps.require_ref::<IndirectPredEnc>(ty.ty)?,
            tys: args.get_ty(),
            consts: args.get_const(),
        })
    }

    fn acc(
        &self,
        key: vir::ExprSnap<'vir>,
        sel: vir::ExprLifetimeSelector<'vir>,
    ) -> vir::ExprBool<'vir> {
        let pred = self.ind.predicate;
        let (tys, consts) = (self.tys, self.consts);
        vir::expr! { acc([pred](key, [..[tys]], [..[consts]], sel)) }
    }

    /// Extends `base` through `positions` in order.
    fn fold(
        &self,
        base: vir::ExprSnap<'vir>,
        positions: &[LifetimePosition],
    ) -> vir::ExprSnap<'vir> {
        let mut snap = base;
        for &q in positions {
            let sel = self.graph.selector(q);
            snap = self
                .ind
                .extend_from(snap, self.key(q, base), self.tys, self.consts, sel);
        }
        snap
    }

    /// Predicates for `lifetime`'s positions on `snap`, outermost first;
    /// `in_state` maps each key (with `enclosed` flag) to its target state.
    pub fn of(
        &self,
        lifetime: PcgLifetime<'vir>,
        snap: vir::ExprSnap<'vir>,
        mut in_state: impl FnMut(bool, vir::ExprSnap<'vir>) -> vir::ExprSnap<'vir>,
    ) -> Vec<vir::ExprBool<'vir>> {
        self.positions_of(lifetime)
            .into_iter()
            .map(|p| {
                let enclosed = !self.enclosing(p).is_empty();
                self.acc(
                    in_state(enclosed, self.key(p, snap)),
                    self.graph.selector(p),
                )
            })
            .collect()
    }

    /// Predicates for all positions on `snap`, outermost first.
    pub fn all(&self, snap: vir::ExprSnap<'vir>) -> Vec<vir::ExprBool<'vir>> {
        self.positions()
            .into_iter()
            .map(|p| self.acc(self.key(p, snap), self.graph.selector(p)))
            .collect()
    }

    /// The statements giving a copy of the value `snap` its predicates: those of
    /// `copy_ind_Param`, instantiated with the type and cast to it if concrete.
    pub fn copy<E: TaskEncoder>(
        &self,
        snap: vir::ExprSnap<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, E>,
    ) -> Result<Vec<vir::Stmt<'vir>>, EncodeFullError<'vir, E>> {
        if self.graph.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(copy) = self.ind.copy {
            return Ok(self
                .positions()
                .into_iter()
                .map(|p| {
                    copy(
                        self.key(p, snap),
                        self.tys,
                        self.consts,
                        self.graph.selector(p),
                    )
                    .alloc()
                })
                .collect());
        }
        let param = RustTyDecomposition::param();
        let copy = deps
            .require_ref::<IndirectPredEnc>(param)?
            .copy
            .expect("a type parameter's predicate has a copy");
        let snap_cast = deps.require_dep::<GArgsCastEnc<Pure>>(Some(RustTyNormalized {
            param,
            concrete: self.ty,
        }))?;
        let casters = deps.require_ref::<IndirectCastersEnc>((param, self.ty.ty))?;
        let sel_casts = deps
            .require_ref::<LifetimeSelectorEnc>(self.ty.ty)?
            .casts
            .expect("a concrete type's selector has casts");
        let ty = deps.require_dep::<TyExprEnc>(self.ty)?;
        Ok(vir::with_vcx(|vcx| {
            let ty = vcx.alloc_slice(&[ty]);
            self.positions()
                .into_iter()
                .flat_map(|p| {
                    let key = self.key(p, snap);
                    let sel = self.graph.selector(p);
                    let generic_sel = vir::expr! { vcx; [sel_casts.make_generic](sel) };
                    [
                        copy(snap_cast.cast_to_callee_ctx(key), ty, &[], generic_sel).alloc(),
                        (casters.make_concrete)(key, self.tys, self.consts, sel).alloc(),
                    ]
                })
                .collect()
        }))
    }

    pub fn has_positions(&self, lifetime: PcgLifetime<'vir>) -> bool {
        self.graph
            .positions()
            .any(|p| is_position_of(self.graph.lifetime(p), lifetime))
    }

    /// Positions outermost first.
    pub fn positions(&self) -> Vec<LifetimePosition> {
        self.graph.positions_outermost_first().collect()
    }

    /// Enclosing positions whose predicates `p`'s key reads through.
    pub fn enclosing(&self, p: LifetimePosition) -> &[LifetimePosition] {
        self.graph.ancestors(p)
    }

    pub fn positions_of(&self, lifetime: PcgLifetime<'vir>) -> Vec<LifetimePosition> {
        self.positions()
            .into_iter()
            .filter(|&p| is_position_of(self.graph.lifetime(p), lifetime))
            .collect()
    }

    /// The path of generic arguments to `p` (see `EnclosureGraph`).
    pub fn path(&self, p: LifetimePosition) -> &[usize] {
        self.graph.path(p)
    }

    pub fn key(&self, p: LifetimePosition, snap: vir::ExprSnap<'vir>) -> vir::ExprSnap<'vir> {
        self.fold(snap, self.graph.ancestors(p))
    }

    /// Key for positions enclosed by exactly `enclosing` (e.g. a `&mut`
    /// referent with no positions).
    pub fn key_enclosed_by(
        &self,
        enclosing: &[LifetimePosition],
        snap: vir::ExprSnap<'vir>,
    ) -> vir::ExprSnap<'vir> {
        self.fold(snap, enclosing)
    }

    /// Key of `p` on `snap` with enclosing positions grafted from `from`.
    pub fn graft_enclosing(
        &self,
        p: LifetimePosition,
        mut snap: vir::ExprSnap<'vir>,
        from: vir::ExprSnap<'vir>,
    ) -> vir::ExprSnap<'vir> {
        for &q in self.graph.ancestors(p) {
            let sel = self.graph.selector(q);
            snap = self.ind.graft.call()(snap, self.tys, self.consts, from, sel);
        }
        snap
    }

    /// Whether the predicates have a body (see `IndirectPredRef::has_body`).
    pub fn has_body(&self) -> bool {
        self.ind.has_body
    }

    /// Shallow snapshot (`value` with every reference collapsed).
    pub fn shallow(&self, value: vir::ExprSnap<'vir>) -> vir::ExprSnap<'vir> {
        if self.graph.is_empty() {
            return value;
        }
        self.ind.shallow.call()(value, self.tys, self.consts)
    }

    /// Key of `p` for a full `value` (shallow snapshot with `p`'s enclosing
    /// positions grafted back from `value`).
    pub fn key_of_value(
        &self,
        p: LifetimePosition,
        value: vir::ExprSnap<'vir>,
    ) -> vir::ExprSnap<'vir> {
        self.graft_enclosing(p, self.shallow(value), value)
    }

    pub fn predicate(
        &self,
        p: LifetimePosition,
        snap: vir::ExprSnap<'vir>,
    ) -> vir::PredicateApp<'vir> {
        self.predicate_with_key(p, self.key(p, snap))
    }

    pub fn predicate_with_key(
        &self,
        p: LifetimePosition,
        key: vir::ExprSnap<'vir>,
    ) -> vir::PredicateApp<'vir> {
        (self.ind.predicate)(key, self.tys, self.consts, self.graph.selector(p))(None)
    }

    /// For an array, the element predicate at `index`/`value` for position `p`.
    pub fn element_predicate(
        &self,
        p: LifetimePosition,
        index: vir::ExprCSnap<'vir>,
        value: vir::ExprSnap<'vir>,
    ) -> Option<vir::PredicateApp<'vir>> {
        let element = self.ind.element?;
        Some(element(
            index,
            value.downcast_ty(),
            self.tys,
            self.consts,
            self.graph.selector(p),
        )(None))
    }

    pub fn arg_positions(&self, arg: usize) -> Vec<LifetimePosition> {
        self.graph.arg_positions(arg)
    }

    /// Positions of a reference's referent (generic argument 1).
    pub fn referent_positions(&self) -> Vec<LifetimePosition> {
        self.arg_positions(1)
    }

    pub fn selector(&self, p: LifetimePosition) -> vir::ExprLifetimeSelector<'vir> {
        self.graph.selector(p)
    }

    pub fn deep_snap(&self, snap: vir::ExprSnap<'vir>) -> vir::ExprSnap<'vir> {
        self.fold(snap, &self.positions())
    }

    /// Extends `snap` through `positions` and their enclosing positions.
    pub fn deep_snap_at(
        &self,
        snap: vir::ExprSnap<'vir>,
        positions: &[LifetimePosition],
    ) -> vir::ExprSnap<'vir> {
        let included = self
            .positions()
            .into_iter()
            .filter(|p| {
                positions
                    .iter()
                    .any(|q| q == p || self.graph.ancestors(*q).contains(p))
            })
            .collect::<Vec<_>>();
        self.fold(snap, &included)
    }

    pub fn deep_snap_except(
        &self,
        snap: vir::ExprSnap<'vir>,
        excluded: &[LifetimePosition],
    ) -> vir::ExprSnap<'vir> {
        let positions = self
            .positions()
            .into_iter()
            .filter(|p| !excluded.contains(p))
            .collect::<Vec<_>>();
        self.fold(snap, &positions)
    }
}

/// Matches by lifetime value rather than PCG lifetime index, which counts each
/// lifetime only once.
fn is_position_of<'tcx>(position: GeneralizedLifetime<'tcx>, lifetime: PcgLifetime<'tcx>) -> bool {
    match (position, lifetime) {
        (GeneralizedLifetime::Region(r), PcgLifetime::Region(l)) => PcgRegion::from(r) == l,
        // The decomposition of a type parameter or alias has it as its only
        // argument.
        (GeneralizedLifetime::RegionsIn(param), PcgLifetime::RegionsIn(opaque)) => {
            vir::with_vcx(|vcx| param.args.args()[0].expect_ty() == opaque.ty(vcx.tcx()))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use pcg::borrow_pcg::GeneralizedLifetime as PcgLifetime;
    use prusti_rustc_interface::{middle::ty, span::DUMMY_SP};
    use task_encoder::TaskEncoder;

    use super::TyUseIndirect;
    use crate::encoders::ty::{
        RustTyDecomposition,
        generics::{GArgsTyEnc, lifetime_position::LifetimePositionEnc},
        indirect_pred::IndirectPredEnc,
        pure::TyPureEnc,
        test_util::{simplified, with_type_alias},
    };

    /// Calls `f` with `type X`'s node predicates, the named lifetime/param, and snapshot `x`.
    fn with_node<R: Send>(
        src: &str,
        name: &str,
        f: impl for<'vir> FnOnce(&TyUseIndirect<'vir>, PcgLifetime<'vir>, vir::ExprSnap<'vir>) -> R
        + Send,
    ) -> R {
        let name = name.to_string();
        with_type_alias(src, move |ty: RustTyDecomposition<'_>| {
            let (_, _, graph) = LifetimePositionEnc::encode(ty, true, DUMMY_SP)
                .unwrap()
                .unwrap();
            let (ind, _, _) = IndirectPredEnc::encode(ty.ty, true, DUMMY_SP)
                .unwrap()
                .unwrap();
            let (_, _, args) = GArgsTyEnc::encode(ty.args, true, DUMMY_SP)
                .unwrap()
                .unwrap();
            let (pure, _, _) = TyPureEnc::encode(ty.ty, true, DUMMY_SP).unwrap().unwrap();
            let nodes = TyUseIndirect {
                ty,
                graph,
                ind,
                tys: args.get_ty(),
                consts: args.get_const(),
            };
            let lifetime = ty
                .args
                .args()
                .iter()
                .flat_map(|arg| arg.walk())
                .find_map(|arg| match arg.kind() {
                    ty::GenericArgKind::Lifetime(region) if region.to_string() == name => {
                        Some(PcgLifetime::Region(region.into()))
                    }
                    ty::GenericArgKind::Type(arg_ty) if arg_ty.to_string() == name => {
                        Some(PcgLifetime::RegionsIn(arg_ty.try_into().unwrap()))
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("`X` has no lifetime or parameter `{name}`"));
            let x = vir::with_vcx(|vcx| vcx.mk_local_ex(vcx.mk_local_decl("x", pure.snapshot)));
            f(&nodes, lifetime, x)
        })
    }

    fn node(src: &str, name: &str) -> Vec<String> {
        with_node(src, name, |nodes, lifetime, x| {
            nodes
                .of(lifetime, x, |_, key| key)
                .into_iter()
                .map(|pred| format!("{:?}", simplified(pred)))
                .collect()
        })
    }

    #[test]
    fn nested_mutable_references() {
        let src = "type X<'a, 'b> = &'a mut &'b mut i32;";
        assert_eq!(
            node(src, "'a"),
            ["p_Ref_mutable_ind(x, s_Ref_mutable_type(s_Int_i32_type()), p_Ref_mutable_lft_0())"],
        );
        assert_eq!(
            node(src, "'b"),
            [
                "p_Ref_mutable_ind(extend_Ref_mutable(x, s_Ref_mutable_type(s_Int_i32_type()), p_Ref_mutable_lft_0()), s_Ref_mutable_type(s_Int_i32_type()), p_Ref_mutable_ty_0(p_Param_Ref_mutable(p_Ref_mutable_lft_0())))"
            ],
        );
    }

    #[test]
    fn repeated_lifetime() {
        let src = "struct Pair<'c, 'd>(&'c mut i32, &'d mut i32);
                   type X<'a, 'b> = (&'a mut i32, Pair<'a, 'b>);";
        assert_eq!(
            node(src, "'a"),
            [
                "p_2_Tuple_ind(x, s_Ref_mutable_type(s_Int_i32_type()), s_Pair_type(), p_2_Tuple_ty_0(p_Param_Ref_mutable(p_Ref_mutable_lft_0())))",
                "p_2_Tuple_ind(x, s_Ref_mutable_type(s_Int_i32_type()), s_Pair_type(), p_2_Tuple_ty_1(p_Param_Pair(p_Pair_lft_0())))",
            ],
        );
    }

    #[test]
    fn regions_in_type_parameter() {
        assert_eq!(
            node("type X<'a, T> = &'a mut T;", "T"),
            [
                "p_Ref_mutable_ind(extend_Ref_mutable(x, T$1, p_Ref_mutable_lft_0()), T$1, p_Ref_mutable_ty_0(p_Param_all()))"
            ],
        );
    }

    #[test]
    fn shared_reference() {
        assert_eq!(node("type X<'a, 'b> = &'a &'b mut i32;", "'a"), [""; 0]);
    }

    #[test]
    fn deep_snap() {
        let deep_snap = with_node(
            "type X<'a, 'b> = &'a mut &'b mut i32;",
            "'a",
            |nodes, _, x| format!("{:?}", simplified(nodes.deep_snap(x))),
        );
        assert_eq!(
            deep_snap,
            "extend_Ref_mutable(extend_Ref_mutable(x, s_Ref_mutable_type(s_Int_i32_type()), p_Ref_mutable_lft_0()), s_Ref_mutable_type(s_Int_i32_type()), p_Ref_mutable_ty_0(p_Param_Ref_mutable(p_Ref_mutable_lft_0())))",
        );
    }
}
