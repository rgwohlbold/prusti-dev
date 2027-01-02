//! Hoists the types in the bodies of methods into local variables. The body of
//! a method applies predicates and functions to the same few types over and
//! over, and a type can be a large term. Silicon represents a variable by a
//! single symbol, but copies a term that is written out into everything it
//! sends to the SMT solver.

use crate::{gendata::*, refs::*, with_vcx, CastType, Foldable, Folder, VirCtxt, TYPE_TYVAL};
use prusti_rustc_interface::data_structures::fx::{FxHashMap, FxHashSet};

/// Replaces each type constructor application in the body of `method` by a
/// local variable, which the start of the body assigns. Types without
/// arguments stay, as they are as short as a variable. Only types over the
/// arguments of the method are hoisted, as Viper never assigns to those. The functions returning types are total and do not depend on the
/// heap, so that a type has the same value at the start of the body as where it
/// is used. The contract stays as it is: it cannot refer to local variables.
pub fn hoist_types<'vir>(method: Method<'vir>) -> Option<Method<'vir>> {
    with_vcx(|vcx| {
        let mut hoist = HoistTypes {
            vcx,
            in_scope: method.args.iter().map(|arg| arg.name).collect(),
            hoisted: FxHashMap::default(),
            decls: Vec::new(),
        };
        let blocks = method.body?.blocks.fold_with(&mut hoist)?;
        let (entry, rest) = blocks.split_first()?;
        let mut stmts = hoist.decls;
        stmts.extend(entry.stmts);
        let entry: CfgBlock<'vir> = vcx.alloc(CfgBlockGenData {
            label: entry.label,
            stmts: vcx.alloc_slice(&stmts),
            terminator: entry.terminator,
        });
        let blocks = [&[entry], rest].concat();
        Some(vcx.alloc(MethodGenData {
            name: method.name,
            args: method.args,
            rets: method.rets,
            pres: method.pres,
            posts: method.posts,
            body: Some(vcx.alloc(MethodBodyGenData {
                blocks: vcx.alloc_slice(&blocks),
            })),
        }))
    })
}

struct HoistTypes<'vir, 'tcx> {
    vcx: &'vir VirCtxt<'tcx>,
    /// The arguments of the method and the variables of the hoisted types.
    in_scope: FxHashSet<&'vir str>,
    /// The variables of the types hoisted so far, by the applied function and
    /// the [names](Self::name) of its arguments.
    hoisted: FxHashMap<(&'vir str, Vec<&'vir str>), ExprDyn<'vir>>,
    /// The declarations of the variables in [`Self::hoisted`]. A type comes
    /// after the types it is built from.
    decls: Vec<Stmt<'vir>>,
}

impl<'vir> HoistTypes<'vir, '_> {
    /// Identifies a type, whose arguments are already hoisted, if it can be
    /// used at the start of the body: an argument of the method, a hoisted type
    /// or a type without arguments.
    fn name(&self, ty: ExprDyn<'vir>) -> Option<&'vir str> {
        if ty.ty() != TYPE_TYVAL.upcast_ty() {
            return None;
        }
        match ty.kind {
            ExprKindGenData::Local(local) => {
                self.in_scope.contains(local.name).then_some(local.name)
            }
            ExprKindGenData::FuncApp(app) => app.args.is_empty().then_some(app.target),
            _ => None,
        }
    }
}

impl<'vir> Folder<'vir, (), !> for HoistTypes<'vir, '_> {
    fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
        let folded = e.super_fold_with(self);
        let ty = folded.unwrap_or(e);
        let ExprKindGenData::FuncApp(app) = ty.kind else {
            return folded;
        };
        if app.args.is_empty() || ty.ty() != TYPE_TYVAL.upcast_ty() {
            return folded;
        }
        let Some(args) = app.args.iter().map(|arg| self.name(arg)).collect() else {
            return folded;
        };
        let index = self.hoisted.len();
        let var = *self.hoisted.entry((app.target, args)).or_insert_with(|| {
            let name = self.vcx.alloc_str(&format!("_ty{index}"));
            let decl = self.vcx.mk_local_decl(name, TYPE_TYVAL).as_dyn();
            self.in_scope.insert(name);
            self.decls.push(self.vcx.mk_local_decl_stmt(decl, Some(ty)));
            self.vcx.mk_local_ex(decl)
        });
        Some(var)
    }
}
