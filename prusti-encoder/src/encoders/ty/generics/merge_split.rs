use task_encoder::{EncodeFullResult, TaskEncoder, TaskEncoderDependencies};
use vir::{CastType, MethodIdn};

use crate::encoders::ty::{
    RustTyDecomposition,
    indirect_pred::{IndirectPredEnc, IndirectPredRef},
    pure::TyPureEnc,
};

use super::{
    GArgsTyEnc, GenericParamsEnc,
    lifetime_position::{EnclosureGraph, LifetimePosition, LifetimePositionEnc},
    lifetime_selector::path_selector,
};

/// Trusted methods converting between the per-position indirect predicates
/// under `path` and the single `all` predicate at `path` (`p_X_all()` when
/// `path` is empty, otherwise `p_Param_all()` wrapped along `path`).
pub struct MergeSplitEnc;

#[derive(Debug, Clone, Copy)]
pub struct MergeSplit<'vir> {
    pub merge: MergeSplitIdn<'vir>,
    pub split: MergeSplitIdn<'vir>,
}

pub type MergeSplitIdn<'vir> = MethodIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap)>;

impl<'vir> task_encoder::OutputRefAny for MergeSplit<'vir> {}

impl TaskEncoder for MergeSplitEnc {
    task_encoder::encoder_cache!(MergeSplitEnc);
    const ENCODER_NAME: &'static str = "merge/split encoder";

    type TaskDescription<'vir> = (RustTyDecomposition<'vir>, &'vir [usize]);
    type OutputRef<'vir> = MergeSplit<'vir>;
    type OutputFullLocal<'vir> = [vir::Method<'vir>; 2];

    // Instantiations that differ only in their context or lifetimes share the
    // methods.
    fn task_to_key<'vir>((ty, path): &Self::TaskDescription<'vir>) -> Self::TaskKey<'vir> {
        (ty.canonical(), *path)
    }

    fn do_encode_full<'vir>(
        task_key: &Self::TaskKey<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> EncodeFullResult<'vir, Self> {
        let (ty, path) = *task_key;
        let graph = deps.require_dep::<LifetimePositionEnc>(ty)?;
        let merged_sel = path_selector(ty, path, None, deps)?;
        let snapshot = deps.require_ref::<TyPureEnc>(ty.ty)?.snapshot;
        let ind = deps.require_ref::<IndirectPredEnc>(ty.ty)?;
        let params = deps.require_dep::<GenericParamsEnc>(ty.args.context())?;
        let args = deps.require_dep::<GArgsTyEnc>(ty.args)?;
        vir::with_vcx(|vcx| {
            let name = ty.instantiated_name();
            let path_name = path.iter().map(|arg| format!("_{arg}")).collect::<String>();
            let arg_tys = (snapshot, params.ty_args(), params.const_args());
            let merge = MethodIdn::new(
                vir::vir_format_identifier!(vcx, "merge_ind_{name}{path_name}"),
                arg_tys,
            );
            let split = MethodIdn::new(
                vir::vir_format_identifier!(vcx, "split_ind_{name}{path_name}"),
                arg_tys,
            );
            deps.emit_output_ref(*task_key, MergeSplit { merge, split })?;

            let k_decl = vcx.mk_local_decl("k", snapshot);
            // Bind non-local type arguments once with `let` to avoid repeating them in contracts.
            let mut bindings = Vec::new();
            let ty_args: &[vir::ExprTyVal<'vir>] = args.get_ty();
            let tys = ty_args
                .iter()
                .enumerate()
                .map(|(i, &ty_arg)| {
                    if matches!(ty_arg.kind, vir::ExprKindGenData::Local(_)) {
                        return ty_arg;
                    }
                    let name = if ty_args.len() == 1 {
                        "ty".to_string()
                    } else {
                        format!("ty{i}")
                    };
                    let decl = vcx.mk_local_decl(vcx.alloc_str(&name), vir::TYPE_TYVAL);
                    bindings.push((decl, ty_arg));
                    vcx.mk_local_ex(decl)
                })
                .collect::<Vec<_>>();
            let with_bindings = |e: vir::ExprBool<'vir>| {
                bindings
                    .iter()
                    .rev()
                    .fold(e, |e, &(decl, ty_arg)| vcx.mk_let_expr(decl, ty_arg, e))
            };
            let tys = vcx.alloc_slice(&tys);
            let consts = args.get_const();
            let k = vcx.mk_local_ex(k_decl);
            let pred = ind.predicate;
            let acc = |key: vir::ExprSnap<'vir>, sel: vir::ExprLifetimeSelector<'vir>| {
                vir::expr! { vcx; acc([pred](key, [..[tys]], [..[consts]], sel)) }
            };
            // Outermost first, so that each key's extensions are framed by the
            // predicates before it.
            let positions = graph
                .positions_outermost_first()
                .filter(|&p| graph.path(p).starts_with(path))
                .collect::<Vec<_>>();
            let preds = positions
                .iter()
                .map(|&p| {
                    let ancestors = graph
                        .ancestors(p)
                        .iter()
                        .copied()
                        .filter(|&a| graph.path(a).starts_with(path))
                        .collect::<Vec<_>>();
                    let key = extend_in_path(&graph, path, ind, tys, consts, k, &ancestors);
                    acc(key, graph.selector(p))
                })
                .collect::<Vec<_>>();
            let grafted = extend_in_path(&graph, path, ind, tys, consts, k, &positions);
            let merged = acc(k, merged_sel);
            let extended = ind.extend.call()(k, tys, consts, merged_sel);
            let decls = (k_decl, params.ty_decls(), params.const_decls());
            let merge_post =
                conjunction(&[merged, vcx.mk_eq_expr(extended, vcx.mk_old_expr(grafted))]);
            let merge = vcx.mk_method(
                merge,
                decls,
                &[],
                vcx.alloc_slice(&[with_bindings(conjunction(&preds))]),
                vcx.alloc_slice(&[with_bindings(merge_post)]),
                None,
            );
            let mut split_posts = preds;
            split_posts.push(vcx.mk_eq_expr(grafted, vcx.mk_old_expr(extended)));
            let split = vcx.mk_method(
                split,
                decls,
                &[],
                vcx.alloc_slice(&[with_bindings(merged)]),
                vcx.alloc_slice(&[with_bindings(conjunction(&split_posts))]),
                None,
            );
            Ok(([merge, split], ()))
        })
    }

    fn emit_outputs<'vir>(program: &mut task_encoder::Program<'vir>) {
        for methods in Self::all_outputs_local(program) {
            for method in methods {
                program.add_method(method);
            }
        }
    }
}

/// Extends `k` through `positions` in order, computing each key from its
/// enclosing positions under `path` (enclosers outside `path` are already in `k`).
fn extend_in_path<'vir>(
    graph: &EnclosureGraph<'vir>,
    path: &[usize],
    ind: IndirectPredRef<'vir>,
    tys: &'vir [vir::ExprTyVal<'vir>],
    consts: &'vir [vir::ExprCSnap<'vir>],
    k: vir::ExprSnap<'vir>,
    positions: &[LifetimePosition],
) -> vir::ExprSnap<'vir> {
    let mut snap = k;
    for &q in positions {
        let ancestors = graph
            .ancestors(q)
            .iter()
            .copied()
            .filter(|&a| graph.path(a).starts_with(path))
            .collect::<Vec<_>>();
        let key = extend_in_path(graph, path, ind, tys, consts, k, &ancestors);
        snap = ind.extend_from(snap, key, tys, consts, graph.selector(q));
    }
    snap
}

/// Left-associative `&&` so Viper prints a flat conjunction in framing order.
// TODO: `vcx.mk_conj` builds a balanced tree, which keeps long conjunctions shallow but
// prints with parentheses; once it joins short conjunctions from the left, use it here.
fn conjunction<'vir>(parts: &[vir::ExprBool<'vir>]) -> vir::ExprBool<'vir> {
    vir::with_vcx(|vcx| {
        parts
            .iter()
            .copied()
            .reduce(|conj, part| {
                vcx.mk_bin_op_expr(vir::BinOpKind::And, conj, part)
                    .downcast_ty()
            })
            .unwrap_or_else(|| vcx.mk_bool::<true>())
    })
}
