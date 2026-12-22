use prusti_rustc_interface::middle::ty;
use task_encoder::{EncodeFullError, EncodeFullResult, TaskEncoder, TaskEncoderDependencies};
use vir::{CallableIdn, FunctionIdn};

use crate::encoders::ty::{RustTy, RustTyDecomposition};

/// Encodes `p_X_lft_index`, an ADT identifying lifetime positions of `X` by
/// generic argument path (`p_X_all()`, `p_X_lft_i()`, `p_X_ty_j(s)`).
/// Type-parameter payloads use the shared open ADT `p_Param_lft_index` so `X`
/// doesn't depend on instantiation types. For type params, the ADT is
/// `p_Param_lft_index` itself.
pub struct SelectorEnc;

#[derive(Debug, Clone, Copy)]
pub struct Selector<'vir> {
    pub ty: vir::TypeSel<'vir>,
    pub all: FunctionIdn<'vir, (), vir::Sel>,
    /// Selectors for the identity decomposition's generic args, by index.
    pub args: &'vir [SelectorArg<'vir>],
    /// Casts to/from `p_Param_lft_index` (`None` at a type parameter).
    pub casts: Option<SelectorCasts<'vir>>,
}

#[derive(Debug, Clone, Copy)]
pub enum SelectorArg<'vir> {
    Lifetime(FunctionIdn<'vir, (), vir::Sel>),
    /// `p_X_ty_j(s)`, with field destructor `index` and constructor `name` (for discriminators).
    Type {
        constructor: FunctionIdn<'vir, vir::Sel, vir::Sel>,
        index: vir::AdtDestructor<'vir, vir::Sel, vir::Sel>,
        name: &'vir str,
    },
    Const,
}

impl<'vir> SelectorArg<'vir> {
    /// Predicate testing whether `sel` picks this argument's positions.
    pub fn selects(self, sel: vir::ExprSel<'vir>) -> vir::ExprBool<'vir> {
        vir::with_vcx(|vcx| match self {
            SelectorArg::Lifetime(lifetime) => vcx.mk_eq_expr(sel, lifetime()),
            SelectorArg::Type { name, .. } => vcx.mk_adt_discriminator_expr(sel, name),
            SelectorArg::Const => unreachable!("a const argument has no positions"),
        })
    }
}

/// Casts between selectors of `X` and `p_Param_lft_index` (inverses on valid
/// selectors of `X` and `p_Param_all()`).
#[derive(Debug, Clone, Copy)]
pub struct SelectorCasts<'vir> {
    pub make_generic: FunctionIdn<'vir, vir::Sel, vir::Sel>,
    pub make_concrete: FunctionIdn<'vir, vir::Sel, vir::Sel>,
    /// `p_Param_X(s)`, wrapping a selector of `X` into `p_Param_lft_index`.
    wrap: FunctionIdn<'vir, vir::Sel, vir::Sel>,
}

impl<'vir> task_encoder::OutputRefAny for Selector<'vir> {}

#[derive(Debug, Clone)]
pub struct SelectorDecls<'vir> {
    adt: vir::Adt<'vir>,
    wrap: vir::AdtConstructor<'vir>,
    casts: [vir::Function<'vir>; 2],
}

impl SelectorEnc {
    const PARAM_NAME: &str = "Param";
    const UNKNOWN_NAME: &str = "p_Param_Unknown";
    const UNKNOWN_ID: &str = "p_Param_Unknown_id";

    fn adt_name(name: &str) -> String {
        format!("p_{name}_lft_index")
    }

    fn selector_ty<'vir>(name: &str) -> vir::TypeSel<'vir> {
        vir::with_vcx(|vcx| {
            vir::DomainIdn::<vir::Sel>::new(
                vir::ViperIdent::new(vcx.alloc_str(&Self::adt_name(name))),
                0,
            )()
        })
    }
}

impl TaskEncoder for SelectorEnc {
    task_encoder::encoder_cache!(SelectorEnc);
    const ENCODER_NAME: &'static str = "selector encoder";

    type TaskDescription<'vir> = RustTy<'vir>;
    type OutputRef<'vir> = Selector<'vir>;
    type OutputFullLocal<'vir> = Option<SelectorDecls<'vir>>;

    fn task_to_key<'vir>(task: &Self::TaskDescription<'vir>) -> Self::TaskKey<'vir> {
        *task
    }

    fn do_encode_full<'vir>(
        task_key: &Self::TaskKey<'vir>,
        deps: &mut TaskEncoderDependencies<'vir, Self>,
    ) -> EncodeFullResult<'vir, Self> {
        vir::with_vcx(|vcx| {
            let param_ty = Self::selector_ty(Self::PARAM_NAME);
            let param_all = FunctionIdn::new(
                vir::vir_format_identifier!(vcx, "p_{}_all", Self::PARAM_NAME),
                (),
                param_ty,
            );
            // Type params and `dyn Trait` share `p_Param_lft_index`.
            if task_key.specifics.is_param() {
                deps.emit_output_ref(
                    *task_key,
                    Selector {
                        ty: param_ty,
                        all: param_all,
                        args: &[],
                        casts: None,
                    },
                )?;
                return Ok((None, ()));
            }
            let name = task_key.name();
            let ty = Self::selector_ty(name);
            let all = FunctionIdn::new(vir::vir_format_identifier!(vcx, "p_{name}_all"), (), ty);
            let no_fields: &[vir::LocalDeclDyn<'vir>] = &[];
            let mut constructors = vec![vcx.mk_adt_constructor(all.name().to_str(), no_fields)];
            let mut args = Vec::new();
            let (mut lifetimes, mut types) = (0, 0);
            for arg in RustTyDecomposition::identity(task_key).args.args() {
                args.push(match arg.kind() {
                    ty::GenericArgKind::Lifetime(_) => {
                        let lifetime = FunctionIdn::new(
                            vir::vir_format_identifier!(vcx, "p_{name}_lft_{lifetimes}"),
                            (),
                            ty,
                        );
                        lifetimes += 1;
                        constructors
                            .push(vcx.mk_adt_constructor(lifetime.name().to_str(), no_fields));
                        SelectorArg::Lifetime(lifetime)
                    }
                    ty::GenericArgKind::Type(_) => {
                        let constructor = FunctionIdn::new(
                            vir::vir_format_identifier!(vcx, "p_{name}_ty_{types}"),
                            param_ty,
                            ty,
                        );
                        let index = vcx.mk_adt_destructor(
                            vir::vir_format!(vcx, "p_{name}_ty_{types}_index"),
                            ty,
                            param_ty,
                        );
                        types += 1;
                        let field = vcx.mk_local_decl(index.name, param_ty);
                        constructors.push(vcx.mk_adt_constructor(
                            constructor.name().to_str(),
                            vcx.alloc_slice(&[field]),
                        ));
                        SelectorArg::Type {
                            constructor,
                            index,
                            name: constructor.name().to_str(),
                        }
                    }
                    ty::GenericArgKind::Const(_) => SelectorArg::Const,
                });
            }

            let wrap = FunctionIdn::new(
                vir::vir_format_identifier!(vcx, "p_{}_{name}", Self::PARAM_NAME),
                ty,
                param_ty,
            );
            let unwrap = vcx.mk_adt_destructor(
                vir::vir_format!(vcx, "p_{}_{name}_index", Self::PARAM_NAME),
                param_ty,
                ty,
            );
            let wrap_constructor = vcx.mk_adt_constructor(
                wrap.name().to_str(),
                vcx.alloc_slice(&[vcx.mk_local_decl(unwrap.name, ty)]),
            );
            let make_generic = FunctionIdn::new(
                vir::vir_format_identifier!(vcx, "make_generic_sel_{name}"),
                ty,
                param_ty,
            );
            let make_concrete = FunctionIdn::new(
                vir::vir_format_identifier!(vcx, "make_concrete_sel_{name}"),
                param_ty,
                ty,
            );
            deps.emit_output_ref(
                *task_key,
                Selector {
                    ty,
                    all,
                    args: vcx.alloc_slice(&args),
                    casts: Some(SelectorCasts {
                        make_generic,
                        make_concrete,
                        wrap,
                    }),
                },
            )?;

            // Maps `p_X_all()` <-> `p_Param_all()` and wraps all other selectors;
            // `p_Param_X(p_X_all())` is unreachable as a valid selector.
            let s_decl = vcx.mk_local_decl("s", ty);
            let s = vcx.mk_local_ex(s_decl);
            let is_all = vcx.mk_eq_expr(s, all());
            let make_generic_body = vcx.mk_ternary_expr(is_all, param_all(), wrap(s));
            let p_decl = vcx.mk_local_decl("p", param_ty);
            let p = vcx.mk_local_ex(p_decl);
            let p_is_all = vcx.mk_adt_discriminator_expr(p, param_all.name().to_str());
            let make_concrete_body = vcx.mk_ternary_expr(p_is_all, all(), unwrap.call()(p));
            let casts = [
                vcx.mk_function(
                    make_generic,
                    (s_decl,),
                    &[],
                    &[],
                    None,
                    Some(make_generic_body),
                ),
                vcx.mk_function(
                    make_concrete,
                    (p_decl,),
                    &[],
                    &[],
                    None,
                    Some(make_concrete_body),
                ),
            ];
            let adt = vcx.mk_adt(
                vir::ViperIdent::new(vcx.alloc_str(&Self::adt_name(name))),
                &[],
                vcx.alloc_slice(&constructors),
            );
            Ok((
                Some(SelectorDecls {
                    adt,
                    wrap: wrap_constructor,
                    casts,
                }),
                (),
            ))
        })
    }

    /// Emits each type's selector ADT/casts plus the shared `p_Param_lft_index`
    /// ADT. Includes `p_Param_Unknown` to keep the ADT open (like
    /// `s_Param_Unknown`), preventing closed-world case analysis in generic code.
    fn emit_outputs<'vir>(program: &mut task_encoder::Program<'vir>) {
        let outputs = Self::all_outputs_local(program);
        if outputs.is_empty() {
            return;
        }
        vir::with_vcx(|vcx| {
            let param_all = vir::vir_format!(vcx, "p_{}_all", Self::PARAM_NAME);
            let no_fields: &[vir::LocalDeclDyn<'vir>] = &[];
            let mut constructors = vec![vcx.mk_adt_constructor(param_all, no_fields)];
            for decls in outputs.into_iter().flatten() {
                program.add_adt(decls.adt);
                for cast in decls.casts {
                    program.add_function(cast);
                }
                constructors.push(decls.wrap);
            }
            let unknown_args =
                vcx.alloc_array(&[vcx.mk_local_decl(Self::UNKNOWN_ID, vir::TYPE_INT)]);
            constructors.push(vcx.mk_adt_constructor(Self::UNKNOWN_NAME, unknown_args));
            program.add_adt(vcx.mk_adt(
                vir::ViperIdent::new(vcx.alloc_str(&Self::adt_name(Self::PARAM_NAME))),
                &[],
                vcx.alloc_slice(&constructors),
            ));
        })
    }
}

/// Selector for `path` in `ty` (see [`EnclosureGraph::path`]); uses `tail`
/// (or all positions if `None`) when `path` ends at a type parameter.
///
/// [`EnclosureGraph::path`]: super::lifetime_position::EnclosureGraph::path
pub fn path_selector<'vir, E: TaskEncoder>(
    ty: RustTyDecomposition<'vir>,
    path: &[usize],
    tail: Option<vir::ExprSel<'vir>>,
    deps: &mut TaskEncoderDependencies<'vir, E>,
) -> Result<vir::ExprSel<'vir>, EncodeFullError<'vir, E>> {
    let selector = deps.require_ref::<SelectorEnc>(ty.ty)?;
    let Some((&arg, rest)) = path.split_first() else {
        return Ok(match tail {
            Some(tail) if ty.ty.specifics.is_param() => tail,
            Some(_) => unreachable!("a path ends at a type parameter"),
            None => (selector.all)(),
        });
    };
    Ok(match (selector.args[arg], ty.args.args()[arg].kind()) {
        (SelectorArg::Lifetime(lifetime), _) => {
            assert!(rest.is_empty(), "a path ends at a lifetime");
            lifetime()
        }
        (SelectorArg::Type { constructor, .. }, ty::GenericArgKind::Type(arg_ty)) => {
            let arg_ty = RustTyDecomposition::from_ty(arg_ty, ty.args.context());
            // Whole-argument and type-param selectors are already `p_Param_lft_index`;
            // wrap a concrete argument's own selector.
            let inner = if rest.is_empty() && !arg_ty.ty.specifics.is_param() {
                match tail {
                    Some(tail) => tail,
                    None => (deps
                        .require_ref::<SelectorEnc>(RustTyDecomposition::param())?
                        .all)(),
                }
            } else {
                let inner = path_selector(arg_ty, rest, tail, deps)?;
                match deps.require_ref::<SelectorEnc>(arg_ty.ty)?.casts {
                    Some(casts) => (casts.wrap)(inner),
                    None => inner,
                }
            };
            constructor(inner)
        }
        _ => unreachable!("a path leads through a constant"),
    })
}
