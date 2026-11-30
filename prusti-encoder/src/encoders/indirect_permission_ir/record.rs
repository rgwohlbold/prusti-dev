//! The IndirectPermissionIR as the impure encoder writes it: next to every
//! statement it emits, the encoder writes the IR operations of that
//! statement, and where it handles a PCG node it says which (the node of
//! each predicate it folds or unfolds, the nodes the bodies consist of, the
//! nodes the PCG renames, the edges it ignores). The blocks are those the
//! encoder builds.
//!
//! The operations still refer to the VIR expressions of their predicates,
//! calls and conditions: the bodies of the predicates and the contracts of
//! the callees are only known once the whole program is encoded, when
//! [`super::finish`] instantiates them and turns the record into the
//! plain-data IR.

use rustc_hash::FxHashMap;

use super::ir::is_indirect;

/// Whether the encoder records the IR: whether it is written (see
/// [`super`]).
pub fn enabled() -> bool {
    std::env::var_os("INDIRECT_PERMISSION_IR").is_some()
}

/// An operation the encoder wrote.
#[derive(Clone)]
pub enum Op<'vir> {
    /// A fold of `app`, the predicate of `node`, from the predicates of
    /// the `children` nodes, which are the `parts` of its place (if given,
    /// one per child; see [`super::ir::Stmt::Fold`]).
    Fold {
        app: vir::PredicateApp<'vir>,
        node: Option<String>,
        children: Vec<String>,
        parts: Vec<String>,
        /// The discriminant of the variant that the folded value is known to
        /// be in (e.g. just assigned), which decides the guards of the body.
        discr: Option<vir::ExprDyn<'vir>>,
    },
    /// An unfold of `app`, the predicate of `node`, into the predicates of
    /// the `children` nodes, which are the `parts` of its place.
    Unfold {
        app: vir::PredicateApp<'vir>,
        node: Option<String>,
        children: Vec<String>,
        parts: Vec<String>,
    },
    Inhale(vir::ExprBool<'vir>),
    Exhale(vir::ExprBool<'vir>),
    /// A package of `wand` by `script`; the predicates of each side are
    /// of the tags `sides` (see [`super::ir::Instance::node`]), if given.
    Package {
        wand: vir::Wand<'vir>,
        script: Vec<Op<'vir>>,
        sides: Sides,
    },
    Apply {
        wand: vir::Wand<'vir>,
        sides: Sides,
    },
    /// A call. All the indirect predicates of its contract are of the tag
    /// `node`, if given (e.g. a cast of a node's predicate between its
    /// generic and its concrete form, or the adjustment of an argument's);
    /// otherwise those of each callee parameter (the method's arguments,
    /// result first) are of a node of the caller's place in `places`, where
    /// known.
    Call {
        call: vir::MethodCall<'vir>,
        node: Option<String>,
        places: Vec<Option<String>>,
    },
    If {
        cond: vir::ExprBool<'vir>,
        then: Vec<Op<'vir>>,
        els: Vec<Op<'vir>>,
    },
    /// An assignment of a local: a path flag, or a temporary that keys are
    /// written with.
    Assign {
        var: &'vir str,
        value: vir::ExprDyn<'vir>,
    },
    Note(String),
    /// The PCG renamed the node `from` to `to`.
    Rename {
        from: String,
        to: String,
    },
    /// A PCG edge the encoder emits no operation for that passes the
    /// predicates of the nodes `from` to the nodes `to`.
    Transfer {
        from: Vec<String>,
        to: Vec<String>,
    },
    /// A PCG edge or action the encoder ignores.
    Ignored(String),
    /// The start of a PCG point (see [`super::ir::Stmt::Point`]).
    Point {
        name: String,
        before: super::ir::Leaves,
        after: super::ir::Leaves,
    },
}

/// The tags of the predicates of a wand's sides, where known.
#[derive(Clone, Default)]
pub struct Sides {
    pub lhs: Option<String>,
    pub rhs: Option<String>,
}

#[derive(Clone)]
pub enum Terminator<'vir> {
    Goto(String),
    GotoIf {
        value: vir::ExprDyn<'vir>,
        targets: Vec<(vir::ExprDyn<'vir>, String, Vec<Op<'vir>>)>,
        otherwise: String,
        otherwise_ops: Vec<Op<'vir>>,
    },
    Exit,
    AssumeFalse,
}

#[derive(Clone)]
pub struct Block<'vir> {
    pub label: String,
    pub invariants: Vec<vir::ExprBool<'vir>>,
    pub ops: Vec<Op<'vir>>,
    pub terminator: Terminator<'vir>,
}

/// The record of a method: its contract, with the nodes of the indirect
/// predicates of each part where the encoder knows them, in order, and its
/// blocks.
#[derive(Clone)]
pub struct Method<'vir> {
    pub name: String,
    pub pres: Vec<(vir::ExprBool<'vir>, Option<Vec<String>>)>,
    pub posts: Vec<(vir::ExprBool<'vir>, Option<Vec<String>>)>,
    pub blocks: Vec<Block<'vir>>,
}

impl std::fmt::Debug for Method<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IndirectPermissionIR record of {}", self.name)
    }
}

/// The operations the encoder wrote, by the statement they were written
/// next to.
#[derive(Default)]
pub struct Recorder<'vir> {
    ops: FxHashMap<*const vir::StmtData<'vir>, Vec<Op<'vir>>>,
}

impl<'vir> Recorder<'vir> {
    /// Writes `ops` as the operations of `stmt`.
    pub fn write(&mut self, stmt: vir::Stmt<'vir>, ops: Vec<Op<'vir>>) {
        self.ops.insert(stmt as *const _, ops);
    }

    /// Whether operations were written for `stmt`.
    pub fn has(&self, stmt: vir::Stmt<'vir>) -> bool {
        self.ops.contains_key(&(stmt as *const _))
    }

    /// The operations of `stmt`: those written for it, or else what the
    /// statement does, without the nodes (for the statements the encoder
    /// emits other than one by one, e.g. those of the start block).
    pub fn ops(&self, stmt: vir::Stmt<'vir>) -> Vec<Op<'vir>> {
        match self.ops.get(&(stmt as *const _)) {
            Some(ops) => ops.clone(),
            None => self.ops_of(stmt),
        }
    }

    fn all(&self, stmts: &[vir::Stmt<'vir>]) -> Vec<Op<'vir>> {
        stmts.iter().flat_map(|s| self.ops(s)).collect()
    }

    /// What `stmt` does to indirect predicates and path flags, without
    /// nodes: the operations an emitted statement gets unless the encoder
    /// writes them.
    pub fn ops_of(&self, stmt: vir::Stmt<'vir>) -> Vec<Op<'vir>> {
        match stmt.kind {
            vir::StmtKindGenData::Fold(app) if is_indirect(app.target) => vec![Op::Fold {
                app,
                node: None,
                children: Vec::new(),
                parts: Vec::new(),
                discr: None,
            }],
            vir::StmtKindGenData::Unfold(app) if is_indirect(app.target) => vec![Op::Unfold {
                app,
                node: None,
                children: Vec::new(),
                parts: Vec::new(),
            }],
            vir::StmtKindGenData::Inhale(e) => vec![Op::Inhale(e)],
            vir::StmtKindGenData::Exhale(e) => vec![Op::Exhale(e)],
            vir::StmtKindGenData::Package(wand, script) => vec![Op::Package {
                wand,
                script: self.all(script),
                sides: Sides::default(),
            }],
            vir::StmtKindGenData::Apply(wand) => vec![Op::Apply {
                wand,
                sides: Sides::default(),
            }],
            vir::StmtKindGenData::MethodCall(call) => vec![Op::Call {
                call,
                node: None,
                places: Vec::new(),
            }],
            vir::StmtKindGenData::If(cond, then, els) => {
                let (then, els) = (self.all(then), self.all(els));
                if then.is_empty() && els.is_empty() {
                    Vec::new()
                } else {
                    vec![Op::If { cond, then, els }]
                }
            }
            vir::StmtKindGenData::PureAssign(assign) => match assign.lhs.kind {
                vir::ExprKindGenData::Local(local) => vec![Op::Assign {
                    var: local.name,
                    value: assign.rhs,
                }],
                _ => Vec::new(),
            },
            vir::StmtKindGenData::LocalDecl(decl, Some(init)) => vec![Op::Assign {
                var: decl.name,
                value: *init,
            }],
            vir::StmtKindGenData::Comment(c)
                if !c.starts_with("(ignoring)") && !c.starts_with("ignored") =>
            {
                vec![Op::Note(c.to_string())]
            }
            vir::StmtKindGenData::Label(l) => vec![Op::Note(format!("label {l}"))],
            _ => Vec::new(),
        }
    }

    /// The record of a method with the blocks `blocks`, as the encoder
    /// built them.
    pub fn method(
        &self,
        name: String,
        pres: Vec<(vir::ExprBool<'vir>, Option<Vec<String>>)>,
        posts: Vec<(vir::ExprBool<'vir>, Option<Vec<String>>)>,
        blocks: &[vir::CfgBlock<'vir>],
    ) -> Method<'vir> {
        let blocks = blocks
            .iter()
            .map(|block| {
                let terminator = match block.terminator {
                    vir::TerminatorStmtGenData::Goto(label) => Terminator::Goto(label.name()),
                    vir::TerminatorStmtGenData::GotoIf(goto) => Terminator::GotoIf {
                        value: goto.value,
                        targets: goto
                            .targets
                            .iter()
                            .map(|t| (t.value, t.label.name(), self.all(t.statements)))
                            .collect(),
                        otherwise: goto.otherwise.name(),
                        otherwise_ops: self.all(goto.otherwise_statements),
                    },
                    vir::TerminatorStmtGenData::Exit => Terminator::Exit,
                    vir::TerminatorStmtGenData::AssumeFalse
                    | vir::TerminatorStmtGenData::Dummy(_) => Terminator::AssumeFalse,
                };
                Block {
                    label: block.label.label.name(),
                    invariants: block.label.invariants.to_vec(),
                    ops: self.all(block.stmts),
                    terminator,
                }
            })
            .collect();
        Method {
            name,
            pres,
            posts,
            blocks,
        }
    }
}
