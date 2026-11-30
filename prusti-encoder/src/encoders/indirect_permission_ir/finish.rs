//! Turns the encoder's record of a method (see [`super::record`]) into the
//! plain-data IndirectPermissionIR once the whole program is encoded: the
//! bodies of the predicates it folds or unfolds, and the contracts of the
//! methods it calls, are instantiated from the program's definitions, and
//! the keys are printed in a canonical form, so that the IR needs no type
//! information to be checked.

use rustc_hash::FxHashMap;

use vir::{CastType, ExprDyn, Foldable, Folder};

use super::{ir::*, record};

/// The canonical text of an expression: its Viper text without positions
/// and with whitespace collapsed.
pub fn text<T: std::fmt::Debug>(e: T) -> String {
    let raw = format!("{e:?}");
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw.as_str();
    while let Some(start) = rest.find("/*p:") {
        out.push_str(&rest[..start]);
        match rest[start..].find("*/") {
            Some(end) => rest = &rest[start + end + 2..],
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Replaces locals by expressions.
struct Subst<'a, 'vir> {
    map: &'a FxHashMap<&'vir str, ExprDyn<'vir>>,
}

impl<'vir> Folder<'vir, (), !> for Subst<'_, 'vir> {
    fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
        if let vir::ExprKindGenData::Local(local) = e.kind
            && let Some(replacement) = self.map.get(local.name)
        {
            return Some(*replacement);
        }
        e.super_fold_with(self)
    }
}

/// Removes the `old` expressions that do not change what an expression
/// denotes: one directly inside another of the same label, which evaluates
/// in the state it is already in, and one around a local, which no state
/// changes (e.g. `old[l](f(old[l](_0p)))` becomes `old[l](f(_0p))`).
struct OldNorm<'vir, 'tcx> {
    vcx: &'vir vir::VirCtxt<'tcx>,
    /// The label of the innermost enclosing `old`.
    label: Option<vir::OldLabel<'vir>>,
}

impl<'vir> Folder<'vir, (), !> for OldNorm<'vir, '_> {
    fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
        let vir::ExprKindGenData::Old(old) = e.kind else {
            return e.super_fold_with(self);
        };
        if matches!(old.expr.kind, vir::ExprKindGenData::Local(_)) {
            return Some(old.expr);
        }
        if self.label == Some(old.label) {
            return Some(old.expr.fold_with(self).unwrap_or(old.expr));
        }
        let outer = self.label.replace(old.label);
        let inner = old.expr.fold_with(self);
        self.label = outer;
        inner.map(|inner| self.vcx.mk_old(inner, old.label))
    }
}

pub struct Finisher<'p, 'vir, 'tcx> {
    vcx: &'vir vir::VirCtxt<'tcx>,
    predicates: FxHashMap<&'vir str, vir::Predicate<'vir>>,
    methods: FxHashMap<&'vir str, vir::Method<'vir>>,
    simplify: &'p vir::simplify::SimplifyCtx<'vir>,
    selectors: Selectors<'vir>,
    /// The values assigned to the encoding's temporaries (`_tmpN`) in the
    /// method being finished. Each is assigned once, before it is read, so
    /// a key that names one is written with its value instead, the way the
    /// other keys at that point are written.
    temps: std::cell::RefCell<FxHashMap<&'vir str, ExprDyn<'vir>>>,
    /// The part of a value that each destructor of the program's data types
    /// reads, by the destructor's name (see `body_parts`).
    parts: FxHashMap<&'vir str, String>,
}

/// What the finishing knows about the selectors of indirect predicates: the
/// constructors of their ADTs, and the functions on them that it unfolds.
struct Selectors<'vir> {
    /// Constructor name to the names of its fields (destructors).
    constructors: FxHashMap<&'vir str, Vec<&'vir str>>,
    /// Destructor name to its constructor's name and field index.
    destructors: FxHashMap<&'vir str, (&'vir str, usize)>,
    /// The functions on selectors with a body (e.g. `make_generic_sel_X`).
    functions: FxHashMap<&'vir str, vir::Function<'vir>>,
}

/// A selector term whose outermost constructor is known.
struct Term<'vir> {
    constructor: &'vir str,
    args: Vec<ExprDyn<'vir>>,
}

/// Rewrites what it can decide about selectors: tests of their
/// constructors, their fields, conditionals on these, and the functions on
/// selectors, which it unfolds.
struct SelEval<'a, 'vir, 'tcx> {
    vcx: &'vir vir::VirCtxt<'tcx>,
    selectors: &'a Selectors<'vir>,
    depth: usize,
}

impl<'vir> SelEval<'_, 'vir, '_> {
    fn term(&mut self, e: ExprDyn<'vir>) -> Option<Term<'vir>> {
        match e.kind {
            vir::ExprKindGenData::FuncApp(app) => {
                if self.selectors.constructors.contains_key(app.target) {
                    return Some(Term {
                        constructor: app.target,
                        args: app.args.to_vec(),
                    });
                }
                let unfolded = self.unfold(app)?;
                self.term(unfolded)
            }
            vir::ExprKindGenData::Ternary(t) => match self.bool(t.cond.as_dyn())? {
                true => self.term(t.then),
                false => self.term(t.else_),
            },
            vir::ExprKindGenData::AdtDestructor(inner, d) => {
                let field = self.field(inner, d.name)?;
                self.term(field)
            }
            _ => None,
        }
    }

    /// The field `destructor` of the term `e`.
    fn field(&mut self, e: ExprDyn<'vir>, destructor: &str) -> Option<ExprDyn<'vir>> {
        let (constructor, index) = *self.selectors.destructors.get(destructor)?;
        let term = self.term(e)?;
        (term.constructor == constructor).then(|| term.args.get(index).copied())?
    }

    /// The body of the selector function `app` applied to its arguments.
    fn unfold(&mut self, app: vir::FuncAppGen<'vir, (), !>) -> Option<ExprDyn<'vir>> {
        let function = self.selectors.functions.get(app.target)?;
        let body = function.expr?;
        if self.depth > 16 {
            return None;
        }
        let map = function
            .args
            .iter()
            .zip(app.args.iter())
            .map(|(decl, arg)| (decl.name, *arg))
            .collect::<FxHashMap<_, _>>();
        Some(body.fold_with(&mut Subst { map: &map }).unwrap_or(body))
    }

    /// Whether two selector expressions are equal, if decided.
    fn equal(&mut self, a: ExprDyn<'vir>, b: ExprDyn<'vir>) -> Option<bool> {
        if text(a) == text(b) {
            return Some(true);
        }
        let (ta, tb) = (self.term(a)?, self.term(b)?);
        if ta.constructor != tb.constructor || ta.args.len() != tb.args.len() {
            return Some(false);
        }
        let mut all = Some(true);
        for (x, y) in ta.args.iter().zip(tb.args.iter()) {
            match self.equal(x, y) {
                Some(false) => return Some(false),
                None => all = None,
                Some(true) => {}
            }
        }
        all
    }

    fn bool(&mut self, e: ExprDyn<'vir>) -> Option<bool> {
        match e.kind {
            vir::ExprKindGenData::Const(vir::ConstData::Bool(b)) => Some(*b),
            vir::ExprKindGenData::UnOp(op) if op.kind == vir::UnOpKind::Not => {
                self.bool(op.expr.as_dyn()).map(|b| !b)
            }
            vir::ExprKindGenData::BinOp(op) => match op.kind {
                vir::BinOpKind::And => match (self.bool(op.lhs), self.bool(op.rhs)) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                vir::BinOpKind::Or => match (self.bool(op.lhs), self.bool(op.rhs)) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
                vir::BinOpKind::Implies => match (self.bool(op.lhs), self.bool(op.rhs)) {
                    (Some(false), _) | (_, Some(true)) => Some(true),
                    (Some(true), Some(false)) => Some(false),
                    _ => None,
                },
                vir::BinOpKind::CmpEq => self.equal(op.lhs, op.rhs),
                vir::BinOpKind::CmpNe => self.equal(op.lhs, op.rhs).map(|b| !b),
                _ => None,
            },
            vir::ExprKindGenData::AdtDiscriminator(inner, name) => {
                let term = self.term(inner)?;
                Some(term.constructor == *name)
            }
            vir::ExprKindGenData::Ternary(t) => match self.bool(t.cond.as_dyn())? {
                true => self.bool(t.then),
                false => self.bool(t.else_),
            },
            _ => None,
        }
    }
}

impl<'vir> Folder<'vir, (), !> for SelEval<'_, 'vir, '_> {
    fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
        if matches!(e.ty().kind(), vir::TypeKind::Bool)
            && !matches!(e.kind, vir::ExprKindGenData::Const(_))
            && let Some(b) = self.bool(e)
        {
            return Some(self.vcx.mk_const_expr(vir::ConstData::Bool(b)).as_dyn());
        }
        match e.kind {
            vir::ExprKindGenData::Ternary(t) => {
                if let Some(b) = self.bool(t.cond.as_dyn()) {
                    let chosen = if b { t.then } else { t.else_ };
                    return Some(self.fold_expr(chosen).unwrap_or(chosen));
                }
            }
            vir::ExprKindGenData::AdtDestructor(inner, d) => {
                if let Some(field) = self.field(inner, d.name) {
                    return Some(self.fold_expr(field).unwrap_or(field));
                }
            }
            vir::ExprKindGenData::FuncApp(app) => {
                if let Some(unfolded) = self.unfold(app) {
                    self.depth += 1;
                    let folded = self.fold_expr(unfolded).unwrap_or(unfolded);
                    self.depth -= 1;
                    return Some(folded);
                }
            }
            _ => {}
        }
        e.super_fold_with(self)
    }
}

impl<'p, 'vir, 'tcx> Finisher<'p, 'vir, 'tcx> {
    pub fn new(
        vcx: &'vir vir::VirCtxt<'tcx>,
        program: &task_encoder::Program<'vir>,
        simplify: &'p vir::simplify::SimplifyCtx<'vir>,
    ) -> Self {
        let mut constructors = FxHashMap::default();
        let mut destructors = FxHashMap::default();
        let mut selector_types = Vec::new();
        for adt in program.adts() {
            if !adt.name.ends_with("_lft_index") {
                continue;
            }
            selector_types.push(adt.name);
            for c in adt.constructors {
                for (i, field) in c.args.iter().enumerate() {
                    destructors.insert(field.name, (c.name, i));
                }
                constructors.insert(c.name, c.args.iter().map(|f| f.name).collect());
            }
        }
        let functions = program
            .functions()
            .iter()
            .filter(|f| {
                f.expr.is_some()
                    && (f.name.starts_with("make_generic_sel_")
                        || f.name.starts_with("make_concrete_sel_"))
            })
            .map(|f| (f.name, *f))
            .collect();
        Finisher {
            vcx,
            predicates: program.predicates().iter().map(|p| (p.name, *p)).collect(),
            methods: program.methods().iter().map(|m| (m.name, *m)).collect(),
            simplify,
            selectors: Selectors {
                constructors,
                destructors,
                functions,
            },
            temps: Default::default(),
            parts: destructor_parts(program),
        }
    }

    /// `e` simplified, with what can be decided about selectors decided.
    fn simplified(&self, e: ExprDyn<'vir>) -> ExprDyn<'vir> {
        let e = {
            let temps = self.temps.borrow();
            self.substituted(e, &temps)
        };
        let e = e
            .fold_with(&mut SelEval {
                vcx: self.vcx,
                selectors: &self.selectors,
                depth: 0,
            })
            .unwrap_or(e);
        let e = e
            .fold_with(&mut vir::simplify::Simplify::new(self.vcx, self.simplify))
            .unwrap_or(e);
        e.fold_with(&mut OldNorm {
            vcx: self.vcx,
            label: None,
        })
        .unwrap_or(e)
    }

    fn substituted(
        &self,
        e: ExprDyn<'vir>,
        map: &FxHashMap<&'vir str, ExprDyn<'vir>>,
    ) -> ExprDyn<'vir> {
        if map.is_empty() {
            return e;
        }
        e.fold_with(&mut Subst { map }).unwrap_or(e)
    }

    /// The condition that `value` equals `target`, as a `GotoIf` tests it.
    fn compare(&self, value: ExprDyn<'vir>, target: ExprDyn<'vir>) -> Cond {
        match target.kind {
            vir::ExprKindGenData::Const(vir::ConstData::Bool(true)) => self.cond(value),
            vir::ExprKindGenData::Const(vir::ConstData::Bool(false)) => {
                Cond::Not(Box::new(self.cond(value)))
            }
            _ => Cond::Opaque(format!("{} == {}", text(value), text(target))),
        }
    }

    /// The condition `e` stands for.
    pub fn cond(&self, e: ExprDyn<'vir>) -> Cond {
        match e.kind {
            vir::ExprKindGenData::Const(vir::ConstData::Bool(b)) => {
                if *b {
                    Cond::True
                } else {
                    Cond::False
                }
            }
            vir::ExprKindGenData::Local(local) => Cond::Var(local.name.to_string()),
            vir::ExprKindGenData::UnOp(op) if op.kind == vir::UnOpKind::Not => {
                Cond::Not(Box::new(self.cond(op.expr.as_dyn())))
            }
            vir::ExprKindGenData::BinOp(op) => match op.kind {
                vir::BinOpKind::And => Cond::And(vec![self.cond(op.lhs), self.cond(op.rhs)]),
                vir::BinOpKind::Or => Cond::Or(vec![self.cond(op.lhs), self.cond(op.rhs)]),
                vir::BinOpKind::Implies => Cond::Or(vec![
                    Cond::Not(Box::new(self.cond(op.lhs))),
                    self.cond(op.rhs),
                ]),
                _ => Cond::Opaque(text(e)),
            },
            _ => Cond::Opaque(text(e)),
        }
    }

    fn instance(
        &self,
        ir: &mut IndirectPermissionIR,
        app: vir::PredicateAppGen<'vir, (), !>,
        node: Option<String>,
    ) -> InstanceId {
        let instance = Instance {
            predicate: app.target.to_string(),
            args: app.args.iter().map(|a| text(self.simplified(a))).collect(),
            node,
        };
        let existing = ir.instances.iter().position(|i| *i == instance);
        let id = ir.intern(instance);
        if existing.is_none() {
            let body = self.body(ir, app);
            if let Body::Resources(resources) = &body {
                let parts = self.body_parts(app, resources, ir);
                if parts.iter().any(Option::is_some) {
                    ir.body_parts.insert(id, parts);
                }
            }
            ir.bodies.insert(id, body);
        }
        id
    }

    /// The part of the key that each predicate of the body `resources` of
    /// `app` is of, in order: read off the predicate's definition, where a
    /// predicate of the body is keyed by a part of the key `k` (e.g.
    /// `k.s_Pair_1`, the second field). The definition is instantiated but
    /// for `k`, and its predicates are matched with the body's in order.
    fn body_parts(
        &self,
        app: vir::PredicateAppGen<'vir, (), !>,
        resources: &[Guarded],
        ir: &IndirectPermissionIR,
    ) -> Vec<Option<String>> {
        let preds = resources
            .iter()
            .flat_map(|g| &g.resources)
            .filter_map(|r| match r {
                Resource::Pred(i) => Some(ir.instances[*i].predicate.as_str()),
                Resource::Wand(_) => None,
            })
            .collect::<Vec<_>>();
        let Some(predicate) = self.predicates.get(app.target) else {
            return vec![None; preds.len()];
        };
        let (Some(expr), Some(key)) = (predicate.expr, predicate.args.first()) else {
            return vec![None; preds.len()];
        };
        let map = predicate
            .args
            .iter()
            .zip(app.args.iter())
            .skip(1)
            .map(|(decl, arg)| (decl.name, *arg))
            .collect::<FxHashMap<_, _>>();
        let definition = self.simplified(self.substituted(expr.as_dyn(), &map));
        let mut keyed = Vec::new();
        self.keyed_predicates(definition, key.name, &mut keyed);
        let mut keyed = keyed.into_iter();
        preds
            .into_iter()
            .map(|target| {
                keyed
                    .by_ref()
                    .find(|(t, _)| *t == target)
                    .and_then(|(_, part)| part)
            })
            .collect()
    }

    /// The indirect predicates of `e`, in the order `collect` finds them,
    /// with the part of the local `key` that keys each.
    fn keyed_predicates(
        &self,
        e: ExprDyn<'vir>,
        key: &str,
        out: &mut Vec<(&'vir str, Option<String>)>,
    ) {
        match e.kind {
            vir::ExprKindGenData::BinOp(op) if op.kind == vir::BinOpKind::And => {
                self.keyed_predicates(op.lhs, key, out);
                self.keyed_predicates(op.rhs, key, out);
            }
            vir::ExprKindGenData::BinOp(op) if op.kind == vir::BinOpKind::Implies => {
                if self.cond(op.lhs) != Cond::False {
                    self.keyed_predicates(op.rhs, key, out);
                }
            }
            vir::ExprKindGenData::Ternary(t) => match self.cond(t.cond.as_dyn()) {
                Cond::True => self.keyed_predicates(t.then, key, out),
                Cond::False => self.keyed_predicates(t.else_, key, out),
                _ => {
                    self.keyed_predicates(t.then, key, out);
                    self.keyed_predicates(t.else_, key, out);
                }
            },
            vir::ExprKindGenData::Let(l) => self.keyed_predicates(l.expr, key, out),
            vir::ExprKindGenData::PredicateApp(app) if is_indirect(app.target) => {
                let part = app.args.first().and_then(|k| self.part_of(k, key));
                out.push((app.target, part));
            }
            _ => {}
        }
    }

    /// The part of the local `key` that `e` reads: the first destructor
    /// applied to it.
    fn part_of(&self, e: ExprDyn<'vir>, key: &str) -> Option<String> {
        struct Find<'a, 'vir> {
            key: &'a str,
            parts: &'a FxHashMap<&'vir str, String>,
            found: Option<String>,
        }
        impl<'vir> Folder<'vir, (), !> for Find<'_, 'vir> {
            fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
                if self.found.is_some() {
                    return None;
                }
                if let vir::ExprKindGenData::AdtDestructor(inner, d) = e.kind
                    && let vir::ExprKindGenData::Local(local) = inner.kind
                    && local.name == self.key
                {
                    self.found = self.parts.get(d.name).cloned();
                    return None;
                }
                e.super_fold_with(self)
            }
        }
        let mut find = Find {
            key,
            parts: &self.parts,
            found: None,
        };
        let _ = e.fold_with(&mut find);
        find.found
    }

    /// The body of the predicate instance `app`, instantiated.
    fn body(&self, ir: &mut IndirectPermissionIR, app: vir::PredicateAppGen<'vir, (), !>) -> Body {
        let Some(predicate) = self.predicates.get(app.target) else {
            return Body::Abstract;
        };
        let Some(expr) = predicate.expr else {
            return Body::Abstract;
        };
        let map = predicate
            .args
            .iter()
            .zip(app.args.iter())
            .map(|(decl, arg)| (decl.name, *arg))
            .collect::<FxHashMap<_, _>>();
        let body = self.simplified(self.substituted(expr.as_dyn(), &map));
        Body::Resources(self.resources(ir, body, &FxHashMap::default()))
    }

    /// The body of `app` for a value in the variant with the discriminant
    /// `discr`: its tests of the key's discriminant decided.
    fn body_in_variant(
        &self,
        ir: &mut IndirectPermissionIR,
        app: vir::PredicateAppGen<'vir, (), !>,
        discr: ExprDyn<'vir>,
    ) -> Vec<Guarded> {
        let Some(predicate) = self.predicates.get(app.target) else {
            return Vec::new();
        };
        let Some(expr) = predicate.expr else {
            return Vec::new();
        };
        let Some(key) = predicate.args.first() else {
            return Vec::new();
        };
        // The tests are decided on the definition, where the key is the
        // local `k`, then the rest is instantiated.
        let decided = expr
            .as_dyn()
            .fold_with(&mut DiscrTest {
                vcx: self.vcx,
                key: key.name,
                discr: text(discr),
            })
            .unwrap_or(expr.as_dyn());
        let map = predicate
            .args
            .iter()
            .zip(app.args.iter())
            .map(|(decl, arg)| (decl.name, *arg))
            .collect::<FxHashMap<_, _>>();
        let body = self.simplified(self.substituted(decided, &map));
        self.resources(ir, body, &FxHashMap::default())
    }

    /// The indirect resources that `e` asserts, with the conditions under
    /// which it asserts them. Pure parts and direct predicates are left out.
    pub fn resources(
        &self,
        ir: &mut IndirectPermissionIR,
        e: ExprDyn<'vir>,
        map: &FxHashMap<&'vir str, ExprDyn<'vir>>,
    ) -> Vec<Guarded> {
        let e = self.simplified(self.substituted(e, map));
        let mut out = Vec::new();
        self.collect(ir, e, Cond::True, &mut out);
        out
    }

    fn collect(
        &self,
        ir: &mut IndirectPermissionIR,
        e: ExprDyn<'vir>,
        guard: Cond,
        out: &mut Vec<Guarded>,
    ) {
        let with = |guard: &Cond, c: Cond| match guard {
            Cond::True => c,
            g => Cond::And(vec![g.clone(), c]),
        };
        match e.kind {
            vir::ExprKindGenData::BinOp(op) if op.kind == vir::BinOpKind::And => {
                self.collect(ir, op.lhs, guard.clone(), out);
                self.collect(ir, op.rhs, guard, out);
            }
            vir::ExprKindGenData::BinOp(op) if op.kind == vir::BinOpKind::Implies => {
                match self.cond(op.lhs) {
                    Cond::False => {}
                    Cond::True => self.collect(ir, op.rhs, guard, out),
                    c => self.collect(ir, op.rhs, with(&guard, c), out),
                }
            }
            vir::ExprKindGenData::Ternary(t) => {
                let c = self.cond(t.cond.as_dyn());
                match c {
                    Cond::True => self.collect(ir, t.then, guard, out),
                    Cond::False => self.collect(ir, t.else_, guard, out),
                    c => {
                        self.collect(ir, t.then, with(&guard, c.clone()), out);
                        self.collect(ir, t.else_, with(&guard, Cond::Not(Box::new(c))), out);
                    }
                }
            }
            vir::ExprKindGenData::Let(l) => {
                let map = FxHashMap::from_iter([(l.name, l.val)]);
                let body = self.simplified(self.substituted(l.expr, &map));
                self.collect(ir, body, guard, out);
            }
            vir::ExprKindGenData::PredicateApp(app) if is_indirect(app.target) => {
                let id = self.instance(ir, app, None);
                out.push(Guarded {
                    guard,
                    resources: vec![Resource::Pred(id)],
                });
            }
            vir::ExprKindGenData::Wand(w) => {
                let id = self.wand(ir, w);
                out.push(Guarded {
                    guard,
                    resources: vec![Resource::Wand(id)],
                });
            }
            _ => {}
        }
    }

    /// The wand `w`, its sides' predicates of the tags `sides`.
    fn wand_with(
        &self,
        ir: &mut IndirectPermissionIR,
        w: &vir::WandGen<'vir, (), !>,
        sides: &record::Sides,
    ) -> WandId {
        let none = FxHashMap::default();
        let side = |ir: &mut IndirectPermissionIR, e: ExprDyn<'vir>, tag: &Option<String>| {
            let resources = self.resources(ir, e, &none);
            match tag {
                Some(tag) => of_node(ir, resources, tag),
                None => resources,
            }
        };
        let lhs = side(ir, w.lhs.as_dyn(), &sides.lhs);
        let rhs = side(ir, w.rhs.as_dyn(), &sides.rhs);
        ir.intern_wand(Wand {
            lhs,
            rhs,
            text: text(w),
        })
    }

    fn wand(&self, ir: &mut IndirectPermissionIR, w: vir::WandGen<'vir, (), !>) -> WandId {
        let none = FxHashMap::default();
        let lhs = self.resources(ir, w.lhs.as_dyn(), &none);
        let rhs = self.resources(ir, w.rhs.as_dyn(), &none);
        ir.intern_wand(Wand {
            lhs,
            rhs,
            text: text(w),
        })
    }

    /// The IR of the method the encoder recorded.
    pub fn method(&self, method: &record::Method<'vir>) -> IndirectPermissionIR {
        self.temps.borrow_mut().clear();
        let mut ir = IndirectPermissionIR {
            method: method.name.clone(),
            ..Default::default()
        };
        let none = FxHashMap::default();
        let contract =
            |ir: &mut IndirectPermissionIR,
             parts: &[(vir::ExprBool<'vir>, Option<Vec<String>>)]| {
                let mut out = Vec::new();
                for (e, nodes) in parts {
                    let resources = self.resources(ir, e.as_dyn(), &none);
                    out.extend(with_nodes(ir, resources, nodes.clone()));
                }
                out
            };
        ir.pre = contract(&mut ir, &method.pres);
        ir.post = contract(&mut ir, &method.posts);
        let index: FxHashMap<&str, BlockId> = method
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label.as_str(), i))
            .collect();
        for block in &method.blocks {
            let invariants = block
                .invariants
                .iter()
                .flat_map(|e| self.resources(&mut ir, e.as_dyn(), &none))
                .collect();
            let stmts = self.ops(&mut ir, &block.ops);
            let terminator = match &block.terminator {
                record::Terminator::Goto(label) => Terminator::Goto(index[label.as_str()]),
                record::Terminator::GotoIf {
                    value,
                    targets,
                    otherwise,
                    otherwise_ops,
                } => {
                    let targets = targets
                        .iter()
                        .map(|(target, label, ops)| {
                            let cond = self.compare(value, target);
                            let stmts = self.ops(&mut ir, ops);
                            (cond, index[label.as_str()], stmts)
                        })
                        .collect();
                    let otherwise_stmts = self.ops(&mut ir, otherwise_ops);
                    Terminator::GotoIf {
                        targets,
                        otherwise: index[otherwise.as_str()],
                        otherwise_stmts,
                    }
                }
                record::Terminator::Exit => Terminator::Exit,
                record::Terminator::AssumeFalse => Terminator::AssumeFalse,
            };
            ir.blocks.push(Block {
                label: block.label.clone(),
                invariants,
                stmts,
                terminator,
            });
        }
        ir
    }

    fn ops(&self, ir: &mut IndirectPermissionIR, ops: &[record::Op<'vir>]) -> Vec<Stmt> {
        let none = FxHashMap::default();
        let mut out = Vec::new();
        for op in ops {
            match op {
                record::Op::Fold {
                    app,
                    node,
                    children,
                    parts,
                    discr,
                } => {
                    let inst = self.instance(ir, app, node.clone());
                    let body = discr.map(|discr| self.body_in_variant(ir, app, discr));
                    out.push(Stmt::Fold {
                        inst,
                        children: children.clone(),
                        parts: parts.clone(),
                        body,
                    })
                }
                record::Op::Unfold {
                    app,
                    node,
                    children,
                    parts,
                } => out.push(Stmt::Unfold {
                    inst: self.instance(ir, app, node.clone()),
                    children: children.clone(),
                    parts: parts.clone(),
                }),
                record::Op::Inhale(e) => {
                    let r = self.resources(ir, e.as_dyn(), &none);
                    if !r.is_empty() {
                        out.push(Stmt::Inhale(r));
                    }
                }
                record::Op::Exhale(e) => {
                    let r = self.resources(ir, e.as_dyn(), &none);
                    if !r.is_empty() {
                        out.push(Stmt::Exhale(r));
                    }
                }
                record::Op::Package {
                    wand,
                    script,
                    sides,
                } => {
                    let wand = self.wand_with(ir, wand, sides);
                    let script = self.ops(ir, script);
                    out.push(Stmt::Package { wand, script });
                }
                record::Op::Apply { wand, sides } => {
                    out.push(Stmt::Apply(self.wand_with(ir, wand, sides)))
                }
                record::Op::Call { call, node, places } => {
                    if let Some(mut stmt) = self.call(ir, call, places) {
                        if let (Some(node), Stmt::Call { pre, post, .. }) = (node, &mut stmt) {
                            *pre = of_node(ir, std::mem::take(pre), node);
                            *post = of_node(ir, std::mem::take(post), node);
                        }
                        out.push(stmt);
                    }
                }
                record::Op::If { cond, then, els } => {
                    let cond = self.cond(cond.as_dyn());
                    let then = self.ops(ir, then);
                    let els = self.ops(ir, els);
                    if !then.is_empty() || !els.is_empty() {
                        out.push(Stmt::If { cond, then, els });
                    }
                }
                record::Op::Assign { var, value } => {
                    if var.starts_with("_tmp") && !matches!(value.ty().kind(), vir::TypeKind::Bool)
                    {
                        let value = self.simplified(value);
                        self.temps.borrow_mut().insert(var, value);
                    } else if is_flag_value(value) {
                        out.push(Stmt::Assign {
                            var: var.to_string(),
                            value: self.cond(value),
                        });
                    }
                }
                record::Op::Note(text) => out.push(Stmt::Note(text.clone())),
                record::Op::Rename { from, to } => out.push(Stmt::Rename {
                    from: from.clone(),
                    to: to.clone(),
                }),
                record::Op::Ignored(text) => out.push(Stmt::Ignored(text.clone())),
                record::Op::Point {
                    name,
                    before,
                    after,
                } => out.push(Stmt::Point {
                    name: name.clone(),
                    before: before.clone(),
                    after: after.clone(),
                }),
                record::Op::Transfer { from, to } => out.push(Stmt::Transfer {
                    from: from.clone(),
                    to: to.clone(),
                }),
            }
        }
        out
    }

    /// A call with the indirect resources of the callee's contract,
    /// instantiated with the call's arguments and targets.
    fn call(
        &self,
        ir: &mut IndirectPermissionIR,
        call: &vir::MethodCall<'vir>,
        places: &[Option<String>],
    ) -> Option<Stmt> {
        let none = FxHashMap::default();
        let callee = self.methods.get(call.method)?;
        // A conjunct of the contract that is about one parameter only (its
        // keys read no other) is of a node of that parameter's caller place.
        let params = callee.args.iter().map(|decl| decl.name).collect::<Vec<_>>();
        let tag = |e: ExprDyn<'vir>| -> Option<String> {
            let mut about = Vec::new();
            locals_in(e, &mut about);
            // The places are of the value parameters, which come first; the
            // type and constant parameters after them are left out.
            let mut indices = params
                .iter()
                .enumerate()
                .take(places.len())
                .filter(|(_, name)| about.contains(name))
                .map(|(i, _)| i);
            match (indices.next(), indices.next()) {
                (Some(i), None) => places
                    .get(i)
                    .cloned()
                    .flatten()
                    .map(|place| one_of(&[place_entry(&place)])),
                _ => None,
            }
        };
        let tagged =
            |ir: &mut IndirectPermissionIR, e: ExprDyn<'vir>, resources: Vec<Guarded>| match tag(e)
            {
                Some(tag) => of_node(ir, resources, &tag),
                None => resources,
            };
        let mut map: FxHashMap<&'vir str, ExprDyn<'vir>> = callee
            .args
            .iter()
            .zip(call.args.iter())
            .map(|(decl, arg)| (decl.name, *arg))
            .collect();
        let mut pre = Vec::new();
        for e in callee.pres {
            let resources = self.resources(
                ir,
                self.simplified(self.substituted(e.as_dyn(), &map)),
                &none,
            );
            pre.extend(tagged(ir, e.as_dyn(), resources));
        }
        for (decl, target) in callee.rets.iter().zip(call.targets.iter()) {
            map.insert(
                decl.name,
                self.vcx
                    .mk_local_ex(self.vcx.mk_local_decl(target.name, target.ty))
                    .as_dyn(),
            );
        }
        let mut post = Vec::new();
        for e in callee.posts {
            let resources = self.resources(
                ir,
                self.simplified(self.substituted(e.as_dyn(), &map)),
                &none,
            );
            post.extend(tagged(ir, e.as_dyn(), resources));
        }
        (!pre.is_empty() || !post.is_empty()).then(|| Stmt::Call {
            method: call.method.to_string(),
            pre,
            post,
        })
    }
}

/// Decides the tests `d(key) == c` of the discriminant of the local `key`
/// (`d` a discriminant function) against the discriminant `discr`.
struct DiscrTest<'a, 'vir, 'tcx> {
    vcx: &'vir vir::VirCtxt<'tcx>,
    key: &'a str,
    discr: String,
}

impl<'vir> Folder<'vir, (), !> for DiscrTest<'_, 'vir, '_> {
    fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
        if let vir::ExprKindGenData::BinOp(op) = e.kind
            && op.kind == vir::BinOpKind::CmpEq
        {
            let of_key = |e: ExprDyn<'vir>| {
                matches!(e.kind, vir::ExprKindGenData::FuncApp(app)
                    if app.target.ends_with("_discr")
                        && app.args.len() == 1
                        && matches!(app.args[0].kind, vir::ExprKindGenData::Local(l) if l.name == self.key))
            };
            let other = if of_key(op.lhs) {
                Some(op.rhs)
            } else if of_key(op.rhs) {
                Some(op.lhs)
            } else {
                None
            };
            if let Some(other) = other
                && matches!(
                    other.kind,
                    vir::ExprKindGenData::FuncApp(_) | vir::ExprKindGenData::Const(_)
                )
            {
                let equal = text(other) == self.discr;
                return Some(self.vcx.mk_const_expr(vir::ConstData::Bool(equal)).as_dyn());
            }
        }
        e.super_fold_with(self)
    }
}

/// The part of a value that each destructor of the program's data types
/// reads: a reference's referent, the variant of a type with several
/// constructors, or else the field at the destructor's index.
fn destructor_parts<'vir>(program: &task_encoder::Program<'vir>) -> FxHashMap<&'vir str, String> {
    let mut parts = FxHashMap::default();
    for adt in program.adts() {
        let reference = adt.name.starts_with("s_Ref_mutable");
        let variants = adt.constructors.len() > 1;
        for c in adt.constructors {
            for (i, field) in c.args.iter().enumerate() {
                let part = if reference {
                    "referent".to_string()
                } else if variants {
                    "variant".to_string()
                } else {
                    format!("field {i}")
                };
                parts.insert(field.name, part);
            }
        }
    }
    parts
}

/// The names of the locals that `e` reads.
fn locals_in<'vir>(e: ExprDyn<'vir>, out: &mut Vec<&'vir str>) {
    struct Locals<'a, 'vir>(&'a mut Vec<&'vir str>);
    impl<'vir> Folder<'vir, (), !> for Locals<'_, 'vir> {
        fn fold_expr(&mut self, e: ExprDyn<'vir>) -> Option<ExprDyn<'vir>> {
            if let vir::ExprKindGenData::Local(local) = e.kind {
                self.0.push(local.name);
                return None;
            }
            e.super_fold_with(self)
        }
    }
    let _ = e.fold_with(&mut Locals(out));
}

/// The `resources`, all of whose predicates are of `node`.
fn of_node(ir: &mut IndirectPermissionIR, resources: Vec<Guarded>, node: &str) -> Vec<Guarded> {
    let count = resources
        .iter()
        .flat_map(|g| &g.resources)
        .filter(|r| matches!(r, Resource::Pred(_)))
        .count();
    with_nodes(ir, resources, Some(vec![node.to_string(); count]))
}

/// The `resources` of an expression whose predicates the encoder recorded
/// as of the nodes `nodes`, in order, with those nodes.
fn with_nodes(
    ir: &mut IndirectPermissionIR,
    resources: Vec<Guarded>,
    nodes: Option<Vec<String>>,
) -> Vec<Guarded> {
    let Some(nodes) = nodes else {
        return resources;
    };
    let mut nodes = nodes.into_iter();
    resources
        .into_iter()
        .map(|g| Guarded {
            guard: g.guard,
            resources: g
                .resources
                .into_iter()
                .map(|r| match r {
                    Resource::Pred(i) => match nodes.next() {
                        Some(node) => {
                            let instance = Instance {
                                node: Some(node),
                                ..ir.instances[i].clone()
                            };
                            let tagged = ir.intern(instance);
                            if let Some(body) = ir.bodies.get(&i).cloned() {
                                ir.bodies.entry(tagged).or_insert(body);
                            }
                            Resource::Pred(tagged)
                        }
                        None => Resource::Pred(i),
                    },
                    wand => wand,
                })
                .collect(),
        })
        .collect()
}

/// Whether `e` is a boolean the check can follow as the value of a flag: a
/// constant, a local or a combination of them.
fn is_flag_value(e: ExprDyn<'_>) -> bool {
    match e.kind {
        vir::ExprKindGenData::Const(vir::ConstData::Bool(_)) => true,
        vir::ExprKindGenData::Local(_) => matches!(e.ty().kind(), vir::TypeKind::Bool),
        vir::ExprKindGenData::UnOp(op) => {
            op.kind == vir::UnOpKind::Not && is_flag_value(op.expr.as_dyn())
        }
        vir::ExprKindGenData::BinOp(op) => {
            matches!(op.kind, vir::BinOpKind::And | vir::BinOpKind::Or)
                && is_flag_value(op.lhs)
                && is_flag_value(op.rhs)
        }
        _ => false,
    }
}
