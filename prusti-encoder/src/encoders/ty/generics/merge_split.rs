use prusti_rustc_interface::index::Idx;
use task_encoder::{EncodeFullError, EncodeFullResult, TaskEncoder, TaskEncoderDependencies};
use vir::{CastType, MethodIdn};

use crate::encoders::{
    Pure,
    ty::{
        RustTyDecomposition,
        indirect_pred::{IndirectPredEnc, LifetimePositionBlock},
        lifted::ty_constructor::TyConstructorEnc,
        pure::TyPureEnc,
    },
};

use super::{
    GArgsTyEnc, GenericParamsEnc,
    casters::CastersEnc,
    lifetime_position::{LifetimePosition, LifetimePositionEnc},
    selector::{SelectorEnc, path_selector},
};

/// Trusted methods that merge the indirect predicates of the lifetime
/// positions of an instantiated type at a path of generic arguments, the
/// block of positions of one of its type arguments, into one predicate
/// selecting all of them, and split it again. A call to a generic function
/// merges each block of positions that a position of the callee covers, the
/// regions in one of its type parameters, into the callee's predicate before
/// the call, and splits it after the call. A block may be empty, when the
/// type parameter is instantiated with a type without lifetimes: its
/// predicate is merged from nothing. Both methods state that extending
/// through the merged predicate reads what extending through each position's
/// predicate on its key reads, grafted together.
///
/// A block at a non-empty path is merged into the instantiated type's own
/// predicate, selecting the type argument at the path: the callee sees the
/// outer type. A block at the empty path, all positions of the type, is
/// merged into the predicate of a type parameter instantiated with the type,
/// on the generic snapshot: the callee sees only the parameter. If the type
/// is itself a type parameter, the two are the same predicate.
pub struct MergeSplitEnc;

#[derive(Debug, Clone, Copy)]
pub struct MergeSplit<'vir> {
    pub merge: MergeSplitIdn<'vir>,
    pub split: MergeSplitIdn<'vir>,
}

pub type MergeSplitIdn<'vir> = MethodIdn<'vir, (vir::Snap, vir::ManyTyVal, vir::ManyCSnap)>;

impl<'vir> task_encoder::OutputRefAny for MergeSplit<'vir> {}

/// The instantiated type has a const parameter, which canonical keys do not
/// support yet.
#[derive(Debug, Clone)]
pub struct ConstParamInBlock;

impl TaskEncoder for MergeSplitEnc {
    task_encoder::encoder_cache!(MergeSplitEnc);
    const ENCODER_NAME: &'static str = "merge/split encoder";

    type TaskDescription<'vir> = (RustTyDecomposition<'vir>, &'vir [usize]);
    type OutputRef<'vir> = MergeSplit<'vir>;
    type OutputFullLocal<'vir> = [vir::Method<'vir>; 2];
    type EncodingError = ConstParamInBlock;

    // Instantiations that differ only in their context or lifetimes share the
    // methods.
    fn task_to_key<'vir>((ty, path): &Self::TaskDescription<'vir>) -> Self::TaskKey<'vir> {
        (ty.canonical().unwrap_or(*ty), *path)
    }

    fn do_encode_full<'vir>(
        task_key: &Self::TaskKey<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> EncodeFullResult<'vir, Self> {
        let (ty, path) = *task_key;
        if ty.canonical().is_none() {
            return Err(EncodeFullError::EncodingError(ConstParamInBlock, None));
        }
        let graph = deps.require_dep::<LifetimePositionEnc>(ty)?;
        // A type parameter's own predicate is already the parameter's.
        let to_param = path.is_empty() && !ty.ty.specifics.is_param();
        // The positions at a path are consecutive.
        let in_block = graph
            .positions()
            .filter(|&p| graph.path(p).starts_with(path))
            .collect::<Vec<_>>();
        let (first, end) = match (in_block.first(), in_block.last()) {
            (Some(&first), Some(&last)) => (first, LifetimePosition::new(last.index() + 1)),
            _ => (LifetimePosition::new(0), LifetimePosition::new(0)),
        };
        // The selector of the merged predicate: all positions of the type
        // argument at the path.
        let merged_sel = if to_param {
            (deps
                .require_ref::<SelectorEnc>(RustTyDecomposition::param())?
                .all)()
        } else {
            path_selector(ty, path, None, deps)?
        };
        let snapshot = deps.require_ref::<TyPureEnc>(ty.ty)?.snapshot;
        let ind = deps.require_ref::<IndirectPredEnc>(ty.ty)?;
        let params = deps.require_dep::<GenericParamsEnc>(ty.args.context())?;
        let args = deps.require_dep::<GArgsTyEnc>(ty.args)?;
        let param_target = if to_param {
            let param = RustTyDecomposition::param();
            Some((
                deps.require_ref::<IndirectPredEnc>(param)?,
                deps.require_ref::<CastersEnc<Pure>>((param, ty.ty))?,
                deps.require_ref::<TyConstructorEnc>(ty.ty)?,
            ))
        } else {
            None
        };
        vir::with_vcx(|vcx| {
            let name = ty.instantiated_name();
            let path_name = path.iter().map(|arg| format!("_{arg}")).collect::<String>();
            let kind = if to_param { "param_ind" } else { "ind" };
            let arg_tys = (snapshot, params.ty_args(), params.const_args());
            let merge = MethodIdn::new(
                vir::vir_format_identifier!(vcx, "merge_{kind}_{name}{path_name}"),
                arg_tys,
            );
            let split = MethodIdn::new(
                vir::vir_format_identifier!(vcx, "split_{kind}_{name}{path_name}"),
                arg_tys,
            );
            deps.emit_output_ref(*task_key, MergeSplit { merge, split })?;

            let k_decl = vcx.mk_local_decl("k", snapshot);
            // The contracts name each written-out type argument once, in a `let`.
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
            let block = LifetimePositionBlock {
                graph: &graph,
                first,
                end,
                ind,
                tys: vcx.alloc_slice(&tys),
                consts: args.get_const(),
                k: vcx.mk_local_ex(k_decl),
            };
            let positions = block.positions();
            // Outermost first, so that each key's extensions are framed by the
            // predicates before it.
            let preds = positions
                .iter()
                .map(|&p| block.predicate(block.key(p), graph.selector(p)))
                .collect::<Vec<_>>();
            let grafted = block.fold(&positions);
            let (merged, extended, grafted) = match param_target {
                None => (
                    block.predicate(block.k, merged_sel),
                    ind.extend.call()(block.k, block.tys, block.consts, merged_sel),
                    grafted,
                ),
                Some((param_ind, casters, ty_constructor)) => {
                    let generic = |e: vir::ExprSnap<'vir>| -> vir::ExprSnap<'vir> {
                        casters.make_generic.call()(e.downcast_ty(), block.tys, block.consts)
                            .upcast_ty()
                    };
                    let param_ty = (ty_constructor.ty_constructor)(block.tys, block.consts);
                    let no_consts: &[vir::ExprCSnap<'vir>] = &[];
                    let generic_k = generic(block.k);
                    let merged = vir::expr! { vcx;
                        acc([param_ind.predicate](
                            generic_k,
                            [..[&[param_ty]]],
                            [..[no_consts]],
                            merged_sel
                        ))
                    };
                    let extended =
                        param_ind.extend.call()(generic_k, &[param_ty], no_consts, merged_sel);
                    (merged, extended, generic(grafted))
                }
            };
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

/// `parts` joined by `&&` from the left, which Viper prints as one flat
/// conjunction, in the order the parts frame each other.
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
