//! The IndirectPermissionIR of a method: the operations of the method's
//! Viper encoding on indirect predicates and the magic wands built from
//! them, over the encoding's control-flow graph, with everything the check
//! needs about types (the bodies of the predicate instances) included.
//!
//! The IR is plain data: it can be written to a file and read back, and
//! checked without the encoder (see [`super::check`]).

use rustc_hash::FxHashMap;

use serde::{Deserialize, Serialize};

/// Whether `name` is the name of an indirect predicate.
pub fn is_indirect(name: &str) -> bool {
    name.starts_with("p_") && name.ends_with("_ind")
}

/// The index of an [`Instance`] in [`IndirectPermissionIR::instances`].
pub type InstanceId = usize;
/// The index of a [`Wand`] in [`IndirectPermissionIR::wands`].
pub type WandId = usize;
/// The index of a [`Block`] in [`IndirectPermissionIR::blocks`].
pub type BlockId = usize;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct IndirectPermissionIR {
    /// The name of the Viper method.
    pub method: String,
    /// The predicate instances the method mentions, interned: two instances
    /// are the same if and only if their texts are equal.
    pub instances: Vec<Instance>,
    /// The body of each instance the method folds or unfolds, instantiated
    /// for the instance's arguments, by instance.
    pub bodies: FxHashMap<InstanceId, Body>,
    /// For each body, the part of the key (and so of the place) each of its
    /// predicates is of, in order, where the body's definition says: `field
    /// i`, `variant` or `referent`.
    #[serde(default)]
    pub body_parts: FxHashMap<InstanceId, Vec<Option<String>>>,
    pub wands: Vec<Wand>,
    /// The method's precondition and postcondition, restricted to indirect
    /// predicates and wands.
    pub pre: Vec<Guarded>,
    pub post: Vec<Guarded>,
    /// The blocks of the encoding; the first one is the entry.
    pub blocks: Vec<Block>,
}

/// An instance of an indirect predicate: its name and the canonical texts
/// of its arguments (the key, type and constant arguments, and selector).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Instance {
    pub predicate: String,
    pub args: Vec<String>,
    /// Which predicate this is, as the encoder recorded it, if it did: the
    /// PCG node whose predicate it is (its name, and `#` and the position of
    /// the predicate in the node's type), or a set it is one of (the
    /// element sign, then `e1 | e2 | ..`), whose entries are nodes or places
    /// (the place `P`, the arrow and `*`: one of the nodes of the place `P`).
    /// E.g. a predicate an unfold produced as
    /// part of a body is of one of the unfolded node's children, one that a
    /// call gives back is of a node of the argument's place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
}

impl Instance {
    /// The number of arguments that key the instance: the first, or for an
    /// array element's predicate (`p_X_elem_ind(index, value, ..)`) the
    /// first two.
    fn key_len(&self) -> usize {
        if self.predicate.ends_with("_elem_ind") {
            2
        } else {
            1
        }
    }

    /// The instance without its key, which identifies it up to the key.
    pub fn shape(&self) -> (&str, &[String]) {
        (
            &self.predicate,
            self.args.get(self.key_len()..).unwrap_or(&[]),
        )
    }
}

/// Whether two argument texts may denote the same value: they are equal, or
/// one of them is a projection of an associated type, which Viper resolves
/// with the axioms of the trait impls and the IR does not.
pub fn args_compatible(a: &str, b: &str) -> bool {
    a == b || a.contains("_assoc_type_") || b.contains("_assoc_type_")
}

/// The shapes of the instances on each side of a wand (see
/// [`IndirectPermissionIR::wand_shape`]).
pub type WandShape<'a> = (Vec<(&'a str, &'a [String])>, Vec<(&'a str, &'a [String])>);

/// Whether two shapes, see [`Instance::shape`], may be the same.
pub fn shapes_compatible(a: (&str, &[String]), b: (&str, &[String])) -> bool {
    a.0 == b.0 && a.1.len() == b.1.len() && a.1.iter().zip(b.1).all(|(x, y)| args_compatible(x, y))
}

impl Instance {
    pub fn same_text(&self, other: &Instance) -> bool {
        self.predicate == other.predicate && self.args == other.args
    }
}

/// The entries of a set that a predicate is one of, if `node` names one
/// (see [`Instance::node`]).
pub fn body_children(node: &str) -> Option<Vec<&str>> {
    node.strip_prefix("∈ ")
        .map(|rest| rest.split(" | ").collect())
}

/// The tag of a predicate that is one of the `entries`.
pub fn one_of(entries: &[String]) -> String {
    format!("∈ {}", entries.join(" | "))
}

/// The entry for "one of the nodes of the place `place`".
pub fn place_entry(place: &str) -> String {
    format!("{place}↓*")
}

/// The place of a node, or of a place entry: its name before the arrow.
pub fn place_of(node: &str) -> &str {
    node.split('↓').next().unwrap_or(node)
}

/// A node without its position.
pub fn without_position(node: &str) -> &str {
    node.rsplit_once('#').map_or(node, |(n, _)| n)
}

/// Whether the entry `entry` of a set covers the node `node` (without its
/// position): it is the node, or the node's place. An entry for an
/// unlabelled place also covers the nodes of the place labelled later
/// (`P before L`, the value the place had before `L`): the PCG labels a
/// place whose nodes it does not have without saying so, e.g. a call's
/// result that is moved, so the entry, made before, names that version.
pub fn covers(entry: &str, node: &str) -> bool {
    if entry == node {
        return true;
    }
    // The place `P.**`, the arrow and `*`: one of the nodes of `P` or of the
    // places in it (e.g. the part of an aggregate that holds what was moved
    // into it).
    if let Some(place) = entry.strip_suffix(".**↓*") {
        let of_node = place_of(node);
        return of_node == place
            || of_node
                .strip_prefix(place)
                .is_some_and(|rest| rest.starts_with(['.', '@', '[']));
    }
    let Some(place) = entry.strip_suffix("↓*") else {
        return false;
    };
    let of_node = place_of(node);
    of_node == place
        || (!place.contains(" before ")
            && !place.contains(" after ")
            && of_node
                .strip_prefix(place)
                .is_some_and(|label| label.starts_with(" before ")))
}

/// Whether two tags (see [`Instance::node`]) may name the same predicate:
/// the same node and position; a node and a set covering it; two sets
/// with entries covering each other.
pub fn related(a: &str, b: &str) -> bool {
    match (body_children(a), body_children(b)) {
        (None, None) => a == b,
        (Some(es), None) => es.iter().any(|e| covers(e, without_position(b))),
        (None, Some(es)) => es.iter().any(|e| covers(e, without_position(a))),
        (Some(xs), Some(ys)) => xs
            .iter()
            .any(|x| ys.iter().any(|y| x == y || covers(x, y) || covers(y, x))),
    }
}

impl std::fmt::Display for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}({})", self.predicate, self.args.join(", "))?;
        if let Some(node) = &self.node {
            write!(f, " @ {node}")?;
        }
        Ok(())
    }
}

/// What folding or unfolding an instance means.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Body {
    /// The predicate has no body (e.g. that of a type parameter): the
    /// instance can be neither folded nor unfolded.
    Abstract,
    /// The resources the body consists of. A condition that the
    /// instantiation could not decide stays a guard.
    Resources(Vec<Guarded>),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum Resource {
    Pred(InstanceId),
    Wand(WandId),
}

/// A boolean condition of the encoding, as far as the check can follow it:
/// the boolean locals that encode the path taken (e.g. the flags of the CFG
/// edges) and their combinations. Anything else is opaque, identified by its
/// text.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cond {
    True,
    False,
    Var(String),
    Not(Box<Cond>),
    And(Vec<Cond>),
    Or(Vec<Cond>),
    Opaque(String),
}

impl std::fmt::Display for Cond {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let join = |cs: &[Cond], op: &str| {
            cs.iter()
                .map(|c| format!("({c})"))
                .collect::<Vec<_>>()
                .join(op)
        };
        match self {
            Cond::True => write!(f, "true"),
            Cond::False => write!(f, "false"),
            Cond::Var(v) => write!(f, "{v}"),
            Cond::Not(c) => write!(f, "!({c})"),
            Cond::And(cs) => write!(f, "{}", join(cs, " && ")),
            Cond::Or(cs) => write!(f, "{}", join(cs, " || ")),
            Cond::Opaque(text) => write!(f, "{text}"),
        }
    }
}

/// Resources under a condition.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Guarded {
    pub guard: Cond,
    pub resources: Vec<Resource>,
}

impl Guarded {
    #[cfg(test)]
    pub fn always(resources: Vec<Resource>) -> Self {
        Guarded {
            guard: Cond::True,
            resources,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Wand {
    pub lhs: Vec<Guarded>,
    pub rhs: Vec<Guarded>,
    /// The wand's text, for reports.
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Block {
    pub label: String,
    /// The indirect resources of the block's loop invariants, if it is a
    /// loop head.
    pub invariants: Vec<Guarded>,
    pub stmts: Vec<Stmt>,
    pub terminator: Terminator,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Stmt {
    /// A fold of `inst`, from the predicates of the `children` nodes, as the
    /// encoder recorded them, with the part of the place each child is
    /// (`parts`, one per child, if given): `field i`, `variant`, `referent`,
    /// `element` or `rest`. A predicate of the body is of the children of
    /// its part (see [`IndirectPermissionIR::body_parts`]).
    Fold {
        inst: InstanceId,
        #[serde(default)]
        children: Vec<String>,
        #[serde(default)]
        parts: Vec<String>,
        /// The body of `inst` under what the encoder knows of the folded
        /// value (its variant), instead of `inst`'s body.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body: Option<Vec<Guarded>>,
    },
    /// An unfold of `inst` into the predicates of the `children` nodes.
    Unfold {
        inst: InstanceId,
        #[serde(default)]
        children: Vec<String>,
        #[serde(default)]
        parts: Vec<String>,
    },
    /// The PCG renamed the node `from` to `to`: the predicates of `from` are
    /// `to`'s.
    Rename {
        from: String,
        to: String,
    },
    /// A PCG edge without an operation passes the predicates of the nodes
    /// `from` to the nodes `to`: a predicate of one of `from` is one of
    /// `to`'s.
    Transfer {
        from: Vec<String>,
        to: Vec<String>,
    },
    /// A PCG edge or action that the encoder ignores.
    Ignored(String),
    /// The start of the operations of a PCG point (a phase of a statement,
    /// or a control-flow edge): the PCG's graph before and after its
    /// actions. Only read by the classification of findings.
    Point {
        name: String,
        before: Leaves,
        after: Leaves,
    },
    Inhale(Vec<Guarded>),
    Exhale(Vec<Guarded>),
    /// A package of `wand` that runs `script`.
    Package {
        wand: WandId,
        script: Vec<Stmt>,
    },
    Apply(WandId),
    /// A call of a method, with the indirect resources of its contract.
    Call {
        method: String,
        pre: Vec<Guarded>,
        post: Vec<Guarded>,
    },
    If {
        cond: Cond,
        then: Vec<Stmt>,
        els: Vec<Stmt>,
    },
    /// An assignment of a boolean local that the check follows (a path
    /// flag).
    Assign {
        var: String,
        value: Cond,
    },
    /// A comment of the encoding, e.g. the PCG event that caused the
    /// operations after it.
    Note(String),
}

/// The lifetime-projection nodes of a PCG state that have own predicates,
/// by their names (as in [`Instance::node`], without a position).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Leaves {
    /// The nodes of the graph that no edge blocks.
    pub leaves: Vec<String>,
    /// The nodes of the graph that an edge blocks, with the edges that
    /// block them.
    pub blocked: std::collections::BTreeMap<String, Vec<String>>,
    /// The places with a capability (exclusive, read or shallow
    /// exclusive): the nodes of such a place that the graph does not have
    /// are leaves too.
    pub places: Vec<String>,
    /// The edges of the graph.
    #[serde(default)]
    pub edges: Vec<Edge>,
}

/// An edge of a PCG graph (see [`Leaves`]). The nodes are named as in
/// [`Instance::node`]; a lifetime-projection node without own predicates
/// starts with `~`, a remote or constant one with `remote:`, a place node
/// with `place:`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Edge {
    pub kind: String,
    pub blocked: Vec<String>,
    pub blocking: Vec<String>,
    /// Whether the edge is valid only on some paths.
    pub conditional: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Terminator {
    Goto(BlockId),
    /// Goes to the target of the first condition that holds, after running
    /// its statements; otherwise to `otherwise`.
    GotoIf {
        targets: Vec<(Cond, BlockId, Vec<Stmt>)>,
        otherwise: BlockId,
        otherwise_stmts: Vec<Stmt>,
    },
    Exit,
    AssumeFalse,
}

impl IndirectPermissionIR {
    /// The id of `instance`, which is added if it is new.
    pub fn intern(&mut self, instance: Instance) -> InstanceId {
        if let Some(id) = self.instances.iter().position(|i| *i == instance) {
            return id;
        }
        self.instances.push(instance);
        self.instances.len() - 1
    }

    pub fn intern_wand(&mut self, wand: Wand) -> WandId {
        if let Some(id) = self.wands.iter().position(|w| *w == wand) {
            return id;
        }
        self.wands.push(wand);
        self.wands.len() - 1
    }

    /// A wand without the keys of its predicates: the shapes of the
    /// instances on each side.
    pub fn wand_shape(&self, w: WandId) -> WandShape<'_> {
        let side = |gs: &[Guarded]| {
            let mut shapes = gs
                .iter()
                .flat_map(|g| g.resources.iter())
                .filter_map(|r| match r {
                    Resource::Pred(i) => Some(self.instances[*i].shape()),
                    Resource::Wand(_) => None,
                })
                .collect::<Vec<_>>();
            shapes.sort();
            shapes
        };
        (side(&self.wands[w].lhs), side(&self.wands[w].rhs))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("the IR serializes")
    }

    #[cfg(test)]
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        serde_json::from_str(json)
    }

    pub fn show_resource(&self, resource: &Resource) -> String {
        match resource {
            Resource::Pred(i) => self.instances[*i].to_string(),
            Resource::Wand(w) => self.wands[*w].text.clone(),
        }
    }

    fn show_guarded(&self, guarded: &[Guarded]) -> String {
        guarded
            .iter()
            .map(|g| {
                let resources = g
                    .resources
                    .iter()
                    .map(|r| self.show_resource(r))
                    .collect::<Vec<_>>()
                    .join(" && ");
                if g.guard == Cond::True {
                    resources
                } else {
                    format!("({}) ==> {resources}", g.guard)
                }
            })
            .collect::<Vec<_>>()
            .join(" && ")
    }

    fn show_stmts(&self, stmts: &[Stmt], indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        for stmt in stmts {
            match stmt {
                Stmt::Fold { inst, children, .. } | Stmt::Unfold { inst, children, .. } => {
                    let op = if matches!(stmt, Stmt::Fold { .. }) {
                        "fold"
                    } else {
                        "unfold"
                    };
                    out.push_str(&format!("{pad}{op} {}", self.instances[*inst]));
                    if !children.is_empty() {
                        out.push_str(&format!(" [children {}]", children.join(", ")));
                    }
                    out.push('\n');
                }
                Stmt::Rename { from, to } => out.push_str(&format!("{pad}rename {from} -> {to}\n")),
                Stmt::Ignored(text) => out.push_str(&format!("{pad}ignored {text}\n")),
                Stmt::Point { name, .. } => out.push_str(&format!("{pad}point {name}\n")),
                Stmt::Transfer { from, to } => out.push_str(&format!(
                    "{pad}transfer {} -> {}\n",
                    from.join(", "),
                    to.join(", ")
                )),
                Stmt::Inhale(r) => out.push_str(&format!("{pad}inhale {}\n", self.show_guarded(r))),
                Stmt::Exhale(r) => out.push_str(&format!("{pad}exhale {}\n", self.show_guarded(r))),
                Stmt::Package { wand, script } => {
                    out.push_str(&format!("{pad}package {} {{\n", self.wands[*wand].text));
                    self.show_stmts(script, indent + 1, out);
                    out.push_str(&format!("{pad}}}\n"));
                }
                Stmt::Apply(w) => out.push_str(&format!("{pad}apply {}\n", self.wands[*w].text)),
                Stmt::Call { method, pre, post } => {
                    out.push_str(&format!(
                        "{pad}call {method} pre [{}] post [{}]\n",
                        self.show_guarded(pre),
                        self.show_guarded(post)
                    ));
                }
                Stmt::If { cond, then, els } => {
                    out.push_str(&format!("{pad}if {cond} {{\n"));
                    self.show_stmts(then, indent + 1, out);
                    if !els.is_empty() {
                        out.push_str(&format!("{pad}}} else {{\n"));
                        self.show_stmts(els, indent + 1, out);
                    }
                    out.push_str(&format!("{pad}}}\n"));
                }
                Stmt::Assign { var, value } => out.push_str(&format!("{pad}{var} := {value}\n")),
                Stmt::Note(text) => out.push_str(&format!("{pad}// {text}\n")),
            }
        }
    }

    /// A readable text of one statement, on one line.
    pub fn show_stmt(&self, stmt: &Stmt) -> String {
        let mut out = String::new();
        self.show_stmts(std::slice::from_ref(stmt), 0, &mut out);
        let line = out.lines().map(str::trim).collect::<Vec<_>>().join(" ");
        line.chars().take(400).collect()
    }

    /// A readable text of the IR.
    pub fn show(&self) -> String {
        let mut out = format!("method {}\n", self.method);
        out.push_str(&format!("  requires {}\n", self.show_guarded(&self.pre)));
        out.push_str(&format!("  ensures {}\n", self.show_guarded(&self.post)));
        for (id, block) in self.blocks.iter().enumerate() {
            out.push_str(&format!("block {id} {}\n", block.label));
            if !block.invariants.is_empty() {
                out.push_str(&format!(
                    "  invariant {}\n",
                    self.show_guarded(&block.invariants)
                ));
            }
            self.show_stmts(&block.stmts, 1, &mut out);
            match &block.terminator {
                Terminator::Goto(b) => out.push_str(&format!("  goto {b}\n")),
                Terminator::GotoIf {
                    targets,
                    otherwise,
                    otherwise_stmts,
                } => {
                    for (cond, b, stmts) in targets {
                        out.push_str(&format!("  if {cond} goto {b}\n"));
                        self.show_stmts(stmts, 2, &mut out);
                    }
                    out.push_str(&format!("  else goto {otherwise}\n"));
                    self.show_stmts(otherwise_stmts, 2, &mut out);
                }
                Terminator::Exit => out.push_str("  exit\n"),
                Terminator::AssumeFalse => out.push_str("  assume false\n"),
            }
        }
        out
    }
}
