//! Checks an [`IndirectPermissionIR`] for permission consistency: runs the
//! method's operations on the resources they hold along each path of its
//! control-flow graph, as Viper would, and reports the operations that need
//! a resource that is not held.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::ir::*;

/// Something the check found.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Finding {
    pub kind: FindingKind,
    /// The block the operation is in.
    pub block: String,
    /// The operation, as text.
    pub operation: String,
    /// The resource at issue.
    pub resource: String,
    /// The notes before the operation (e.g. the PCG event it handles).
    pub context: Vec<String>,
    /// For a missing predicate: the predicates held with the same predicate
    /// name, types and selector, for reading.
    pub held: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FindingKind {
    /// A resource is given up that is not held: Viper reports insufficient
    /// permission.
    PermissionError,
    /// A predicate without a body is folded or unfolded.
    AbstractFoldOrUnfold,
    /// An inhale or fold adds a predicate that is held already. Not an
    /// error in Viper, where a predicate can be held more than once (e.g. a
    /// `Copy` value's, which holds no permissions), but a sign of a leak.
    Duplicate,
    /// The paths of the method are too many to explore all of them.
    PathLimit,
}

/// The resources held, as a multiset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Held(BTreeMap<Resource, usize>);

impl Held {
    fn add(&mut self, r: &Resource) -> bool {
        let count = self.0.entry(r.clone()).or_default();
        *count += 1;
        *count == 1
    }

    fn take(&mut self, r: &Resource) -> bool {
        match self.0.get_mut(r) {
            Some(count) if *count > 1 => {
                *count -= 1;
                true
            }
            Some(_) => {
                self.0.remove(r);
                true
            }
            None => false,
        }
    }

    /// What is in both.
    fn intersection(&self, other: &Held) -> Held {
        Held(
            self.0
                .iter()
                .filter_map(|(r, n)| other.0.get(r).map(|m| (r.clone(), (*n).min(*m))))
                .collect(),
        )
    }
}

impl Ord for Resource {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let key = |r: &Resource| match r {
            Resource::Pred(i) => (0, *i),
            Resource::Wand(w) => (1, *w),
        };
        key(self).cmp(&key(other))
    }
}

impl PartialOrd for Resource {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// How a held predicate was found for a wanted one.
enum Found {
    Match(Resource),
    /// Not held: the held predicates of the same predicate name, types and
    /// selector, for the report.
    Missing(Vec<String>),
}

/// One path through the method.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Path {
    held: Held,
    /// The values of the boolean locals and opaque conditions assumed or
    /// assigned on the path.
    known: BTreeMap<Cond, bool>,
    /// The loop heads entered on the path.
    loops: Vec<BlockId>,
    /// Inside a package, the outer state, which the package's script
    /// takes from once its own state lacks a resource.
    outer: Held,
}

impl Path {
    fn eval(&self, c: &Cond) -> Option<bool> {
        match c {
            Cond::True => Some(true),
            Cond::False => Some(false),
            Cond::Var(_) | Cond::Opaque(_) => self.known.get(c).copied(),
            Cond::Not(c) => self.eval(c).map(|b| !b),
            Cond::And(cs) => {
                let mut all = Some(true);
                for c in cs {
                    match self.eval(c) {
                        Some(false) => return Some(false),
                        None => all = None,
                        Some(true) => {}
                    }
                }
                all
            }
            Cond::Or(cs) => {
                let mut any = Some(false);
                for c in cs {
                    match self.eval(c) {
                        Some(true) => return Some(true),
                        None => any = None,
                        Some(false) => {}
                    }
                }
                any
            }
        }
    }

    /// The path with `c` assumed to be `value`, or none if that contradicts
    /// what the path knows.
    fn assume(mut self, c: &Cond, value: bool) -> Option<Path> {
        match (self.eval(c), c) {
            (Some(b), _) => (b == value).then_some(self),
            (None, Cond::Not(inner)) => self.assume(inner, !value),
            (None, Cond::And(cs)) if value => {
                cs.iter().try_fold(self, |p, c| p.assume(c, true))
            }
            (None, Cond::Or(cs)) if !value => {
                cs.iter().try_fold(self, |p, c| p.assume(c, false))
            }
            (None, c) => {
                self.known.insert(c.clone(), value);
                Some(self)
            }
        }
    }

    /// The path split by `c`: the paths on which it holds, and those on
    /// which it does not.
    fn split(self, c: &Cond) -> (Option<Path>, Option<Path>) {
        match self.eval(c) {
            Some(true) => (Some(self), None),
            Some(false) => (None, Some(self)),
            None => (self.clone().assume(c, true), self.assume(c, false)),
        }
    }
}

/// The number of blocks the check visits in a method at most.
const MAX_VISITS: usize = 20_000;

pub struct Checker<'a> {
    ir: &'a IndirectPermissionIR,
    /// The instances: the IR's, and those the check makes when it gives a
    /// node's name to a predicate (after an unfold, or a rename).
    instances: Vec<Instance>,
    index: HashMap<Instance, InstanceId>,
    /// The instance with a body for each instance text.
    with_body: HashMap<(String, Vec<String>), InstanceId>,
    counts: Counts,
    findings: Vec<Finding>,
    seen: HashSet<(FindingKind, String, String)>,
    /// The notes of the encoding before the current operation.
    context: Vec<String>,
    block: String,
}

/// How the predicates taken were found.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Counts {
    /// The same instance.
    pub exact: usize,
    /// The predicate of the same node.
    pub by_node: usize,
    /// A predicate of a set the encoder recorded (e.g. of the children of
    /// a fold or an unfold, or of a node of an argument's place), by its
    /// node or the other's set.
    pub by_children: usize,
    /// A predicate without a node, by its text: where the encoder does not
    /// record nodes yet.
    pub by_text: usize,
    /// Edges and actions the encoder ignores.
    pub ignored: usize,
}

/// What the check of a method found.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Report {
    pub findings: Vec<Finding>,
    pub counts: Counts,
}

/// Checks the method; returns what it found, each finding once.
pub fn check(ir: &IndirectPermissionIR) -> Vec<Finding> {
    check_report(ir).findings
}

pub fn check_report(ir: &IndirectPermissionIR) -> Report {
    let mut with_body = HashMap::new();
    for (&id, _) in &ir.bodies {
        let i = &ir.instances[id];
        with_body.insert((i.predicate.clone(), i.args.clone()), id);
    }
    let mut checker = Checker {
        ir,
        instances: ir.instances.clone(),
        index: ir
            .instances
            .iter()
            .enumerate()
            .map(|(id, i)| (i.clone(), id))
            .collect(),
        with_body,
        counts: Counts::default(),
        findings: Vec::new(),
        seen: HashSet::new(),
        context: Vec::new(),
        block: String::new(),
    };
    checker.run();
    Report {
        findings: checker.findings,
        counts: checker.counts,
    }
}

type WandShape<'a> = (Vec<(&'a str, &'a [String])>, Vec<(&'a str, &'a [String])>);

fn wand_shapes_compatible(a: &WandShape<'_>, b: &WandShape<'_>) -> bool {
    let side = |x: &[(&str, &[String])], y: &[(&str, &[String])]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| shapes_compatible(*p, *q))
    };
    side(&a.0, &b.0) && side(&a.1, &b.1)
}

impl<'a> Checker<'a> {
    fn show(&self, r: &Resource) -> String {
        match r {
            Resource::Pred(i) => self.instances[*i].to_string(),
            Resource::Wand(w) => self.ir.wands[*w].text.clone(),
        }
    }

    fn intern(&mut self, instance: Instance) -> InstanceId {
        if let Some(&id) = self.index.get(&instance) {
            return id;
        }
        self.instances.push(instance.clone());
        self.index.insert(instance, self.instances.len() - 1);
        self.instances.len() - 1
    }

    /// The instance `i` as the predicate of `node`.
    fn with_node(&mut self, i: InstanceId, node: Option<String>) -> InstanceId {
        let instance = Instance {
            node,
            ..self.instances[i].clone()
        };
        self.intern(instance)
    }

    fn report(&mut self, kind: FindingKind, operation: String, resource: &Resource) {
        let resource_text = self.show(resource);
        self.report_text(kind, operation, resource_text);
    }

    fn report_text(&mut self, kind: FindingKind, operation: String, resource_text: String) {
        if !self
            .seen
            .insert((kind, operation.clone(), resource_text.clone()))
        {
            return;
        }
        self.findings.push(Finding {
            kind,
            block: self.block.clone(),
            operation,
            resource: resource_text,
            context: self.context.clone(),
            held: Vec::new(),
        });
    }

    /// Takes `r` from the path; reports it as missing otherwise. Inside a
    /// package, as in Viper, from the package's own state first and from the
    /// outer state then. `children` are the nodes a fold's body consists of,
    /// as the encoder recorded them.
    fn take(&mut self, path: &mut Path, r: &Resource, operation: &str, children: &[String]) -> bool {
        if self.trivial(r) {
            return true;
        }
        let mut candidates = Vec::new();
        for outer in [false, true] {
            let held = if outer { &path.outer } else { &path.held };
            match self.find(held, r, children) {
                Found::Match(found) => {
                    let held = if outer { &mut path.outer } else { &mut path.held };
                    held.take(&found);
                    return true;
                }
                Found::Missing(held) => {
                    if candidates.is_empty() {
                        candidates = held;
                    }
                }
            }
        }
        self.report(FindingKind::PermissionError, operation.to_string(), r);
        if let Some(last) = self.findings.last_mut()
            && last.held.is_empty()
        {
            last.held = candidates;
        }
        false
    }

    /// The resource of `held` that `r` names. A predicate is found by its
    /// node: a held predicate of the same node (and position), or one of a
    /// body that an unfold gave to the unfolded node's children, among them
    /// `r`'s node; a predicate of a fold's body by the fold's `children`.
    /// The keys are not compared: the node says which predicate it is. Only
    /// a predicate without a node on either side, where the encoder does not
    /// record one yet, is found by its text.
    fn find(&mut self, held: &Held, r: &Resource, children: &[String]) -> Found {
        if held.0.contains_key(r) {
            self.counts.exact += 1;
            return Found::Match(r.clone());
        }
        let i = match r {
            Resource::Pred(i) => *i,
            Resource::Wand(w) => {
                // A wand whose sides are written differently, e.g. with
                // `old(e)` in the callee's contract and `old[l](e)` where it
                // is applied.
                let shape = self.ir.wand_shape(*w);
                let same = held
                    .0
                    .keys()
                    .filter_map(|h| match h {
                        Resource::Wand(v)
                            if wand_shapes_compatible(&self.ir.wand_shape(*v), &shape) =>
                        {
                            Some(*v)
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                return match same[..] {
                    [v] => Found::Match(Resource::Wand(v)),
                    _ => Found::Missing(Vec::new()),
                };
            }
        };
        let wanted = self.instances[i].clone();
        let same_shape = held
            .0
            .keys()
            .filter_map(|h| match h {
                Resource::Pred(j)
                    if shapes_compatible(self.instances[*j].shape(), wanted.shape()) =>
                {
                    Some(*j)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        // Among several, the one with the same text, which is no guess.
        let pick = |this: &Self, of: Vec<InstanceId>| -> Option<InstanceId> {
            of.iter()
                .copied()
                .find(|&j| this.instances[j].same_text(&wanted))
                .or_else(|| of.first().copied())
        };
        // A fold's body predicate is one of the fold's children.
        let tag = match (&wanted.node, children) {
            (Some(node), _) => Some(node.clone()),
            (None, []) => None,
            (None, children) => Some(one_of(children)),
        };
        let node = tag.as_deref().filter(|n| body_children(n).is_none());
        if let Some(tag) = &tag {
            if let Some(node) = node {
                let of_node = same_shape
                    .iter()
                    .copied()
                    .filter(|&j| self.instances[j].node.as_deref() == Some(node))
                    .collect();
                if let Some(j) = pick(self, of_node) {
                    self.counts.by_node += 1;
                    return Found::Match(Resource::Pred(j));
                }
            }
            let related_ = same_shape
                .iter()
                .copied()
                .filter(|&j| {
                    self.instances[j]
                        .node
                        .as_deref()
                        .is_some_and(|h| related(h, tag))
                })
                .collect();
            if let Some(j) = pick(self, related_) {
                self.counts.by_children += 1;
                return Found::Match(Resource::Pred(j));
            }
        }
        // Without a node on one side: the same text.
        if let Some(j) = same_shape.iter().copied().find(|&j| {
            let h = &self.instances[j];
            h.same_text(&wanted) && (h.node.is_none() || tag.is_none())
        }) {
            self.counts.by_text += 1;
            return Found::Match(Resource::Pred(j));
        }
        Found::Missing(
            same_shape
                .iter()
                .map(|&j| self.instances[j].to_string())
                .collect(),
        )
    }

    /// Passes the predicates of the nodes `from` to the nodes `to`: each
    /// is one of `to`'s, as the target's type may have other positions.
    fn transfer(&mut self, held: &mut Held, from: &[String], to: &[String]) {
        let mut moved = Held::default();
        for (r, n) in std::mem::take(&mut held.0) {
            let r = match r {
                Resource::Pred(i) => {
                    // A predicate of a set is moved if its entries are all
                    // moved nodes, or places of moved nodes.
                    let of_from = self.instances[i].node.as_deref().is_some_and(|node| {
                        match body_children(node) {
                            Some(entries) => entries
                                .iter()
                                .all(|e| from.iter().any(|f| f == e || covers(e, f))),
                            None => from.iter().any(|f| f == without_position(node)),
                        }
                    });
                    if of_from {
                        Resource::Pred(self.with_node(i, Some(one_of(to))))
                    } else {
                        Resource::Pred(i)
                    }
                }
                wand => wand,
            };
            *moved.0.entry(r).or_default() += n;
        }
        *held = moved;
    }

    /// Renames the node `from` to `to` in the predicates of `held`.
    fn rename(&mut self, held: &mut Held, from: &str, to: &str) {
        let mut renamed = Held::default();
        for (r, n) in std::mem::take(&mut held.0) {
            let r = match r {
                Resource::Pred(i) => {
                    let node = self.instances[i].node.clone();
                    let new = node.as_deref().and_then(|node| {
                        if let Some(cs) = body_children(node) {
                            // A place entry follows the node's place, when
                            // the rename relabels the place.
                            let (from_place, to_place) = (
                                place_entry(place_of(from)),
                                place_entry(place_of(to)),
                            );
                            let renames = |c: &str| {
                                c == from || (c == from_place && from_place != to_place)
                            };
                            cs.iter().any(|c| renames(c)).then(|| {
                                let cs = cs
                                    .iter()
                                    .map(|c| {
                                        if *c == from {
                                            to.to_string()
                                        } else if renames(c) {
                                            to_place.clone()
                                        } else {
                                            c.to_string()
                                        }
                                    })
                                    .collect::<Vec<_>>();
                                one_of(&cs)
                            })
                        } else {
                            let (name, position) = match node.rsplit_once('#') {
                                Some((name, p)) => (name, Some(p)),
                                None => (node, None),
                            };
                            (name == from).then(|| match position {
                                Some(p) => format!("{to}#{p}"),
                                None => to.to_string(),
                            })
                        }
                    });
                    match new {
                        Some(node) => Resource::Pred(self.with_node(i, Some(node))),
                        None => Resource::Pred(i),
                    }
                }
                wand => wand,
            };
            *renamed.0.entry(r).or_default() += n;
        }
        *held = renamed;
    }

    /// Whether `r` is a wand without indirect predicates on either side: one
    /// of direct predicates, which the check leaves out.
    fn trivial(&self, r: &Resource) -> bool {
        matches!(r, Resource::Wand(w)
            if self.ir.wands[*w].lhs.iter().all(|g| g.resources.is_empty())
                && self.ir.wands[*w].rhs.iter().all(|g| g.resources.is_empty()))
    }

    fn give(&mut self, path: &mut Path, r: &Resource, operation: &str) {
        if self.trivial(r) {
            return;
        }
        if !path.held.add(r) {
            self.report(FindingKind::Duplicate, operation.to_string(), r);
        }
    }

    /// The paths after giving up the guarded resources, split by their
    /// guards. A path that lacks one stops.
    fn take_all(&mut self, paths: Vec<Path>, guarded: &[Guarded], operation: &str) -> Vec<Path> {
        self.take_all_of(paths, guarded, operation, &[])
    }

    /// As `take_all`, for a fold's body whose predicates are of the nodes
    /// `children`.
    fn take_all_of(
        &mut self,
        paths: Vec<Path>,
        guarded: &[Guarded],
        operation: &str,
        children: &[Vec<String>],
    ) -> Vec<Path> {
        let mut paths = paths;
        // The predicates are numbered in order, as `children` is.
        let mut first = 0;
        for g in guarded {
            let numbers = (first..)
                .zip(&g.resources)
                .map(|(n, _)| n)
                .collect::<Vec<_>>();
            first += g.resources.len();
            let mut next = Vec::new();
            for path in paths {
                let (yes, no) = path.split(&g.guard);
                if let Some(mut path) = yes {
                    if g.resources.iter().zip(&numbers).all(|(r, &n)| {
                        let of = children.get(n).map_or(&[][..], Vec::as_slice);
                        self.take(&mut path, r, operation, of)
                    }) {
                        next.push(path);
                    }
                }
                next.extend(no);
            }
            paths = next;
        }
        paths
    }

    /// For each predicate of the body of `i` (a fold's or an unfold's), in
    /// order, the `children` of the part of the place it is of: those of its
    /// part (a variant's child is of every part), or all of them if the
    /// parts are not known.
    fn body_children(
        &self,
        i: InstanceId,
        body: &[Guarded],
        children: &[String],
        parts: &[String],
    ) -> Vec<Vec<String>> {
        let instance = &self.instances[i];
        let body_parts = self
            .with_body
            .get(&(instance.predicate.clone(), instance.args.clone()))
            .and_then(|b| self.ir.body_parts.get(b));
        body.iter()
            .flat_map(|g| &g.resources)
            .enumerate()
            .map(|(n, _)| {
                let part = body_parts.and_then(|ps| ps.get(n)).cloned().flatten();
                let of_part = match &part {
                    Some(part) if parts.len() == children.len() => children
                        .iter()
                        .zip(parts)
                        .filter(|(_, p)| *p == part || *p == "variant")
                        .map(|(c, _)| c.clone())
                        .collect::<Vec<_>>(),
                    _ => Vec::new(),
                };
                if of_part.is_empty() {
                    children.to_vec()
                } else {
                    of_part
                }
            })
            .collect()
    }

    fn give_all(&mut self, paths: Vec<Path>, guarded: &[Guarded], operation: &str) -> Vec<Path> {
        let mut paths = paths;
        for g in guarded {
            let mut next = Vec::new();
            for path in paths {
                let (yes, no) = path.split(&g.guard);
                if let Some(mut path) = yes {
                    for r in &g.resources {
                        self.give(&mut path, r, operation);
                    }
                    next.push(path);
                }
                next.extend(no);
            }
            paths = next;
        }
        paths
    }

    fn body(&mut self, path: &Path, i: InstanceId, operation: &str) -> Option<Vec<Guarded>> {
        let instance = &self.instances[i];
        let with_body = self
            .with_body
            .get(&(instance.predicate.clone(), instance.args.clone()))
            .copied();
        match with_body.and_then(|b| self.ir.bodies.get(&b)) {
            Some(Body::Resources(body)) => Some(body.clone()),
            _ => {
                let _ = path;
                self.report(
                    FindingKind::AbstractFoldOrUnfold,
                    operation.to_string(),
                    &Resource::Pred(i),
                );
                None
            }
        }
    }

    fn stmts(&mut self, stmts: &[Stmt], mut paths: Vec<Path>) -> Vec<Path> {
        for stmt in stmts {
            if paths.is_empty() {
                break;
            }
            paths = self.stmt(stmt, paths);
        }
        paths
    }

    fn stmt(&mut self, stmt: &Stmt, paths: Vec<Path>) -> Vec<Path> {
        let ir = self.ir;
        match stmt {
            Stmt::Note(note) => {
                if note.starts_with("label ") {
                    return paths;
                }
                if note.starts_with("[MIR]") {
                    self.context.clear();
                }
                self.context.push(note.clone());
                if self.context.len() > 8 {
                    self.context.remove(0);
                }
                paths
            }
            Stmt::Assign { var, value } => paths
                .into_iter()
                .map(|mut path| {
                    let var = Cond::Var(var.clone());
                    match path.eval(value) {
                        Some(b) => {
                            path.known.insert(var, b);
                        }
                        None => {
                            path.known.remove(&var);
                        }
                    }
                    path
                })
                .collect(),
            Stmt::Fold {
                inst,
                children,
                parts,
                body: known,
            } => {
                let i = *inst;
                let operation = format!("fold {}", self.instances[i]);
                let mut out = Vec::new();
                for path in paths {
                    let body = match known {
                        Some(body) => Some(body.clone()),
                        None => self.body(&path, i, &operation),
                    };
                    let Some(body) = body else {
                        continue;
                    };
                    let of = self.body_children(i, &body, children, parts);
                    for mut path in self.take_all_of(vec![path], &body, &operation, &of) {
                        self.give(&mut path, &Resource::Pred(i), &operation);
                        out.push(path);
                    }
                }
                out
            }
            Stmt::Unfold {
                inst,
                children,
                parts,
            } => {
                let i = *inst;
                let operation = format!("unfold {}", self.instances[i]);
                let mut out = Vec::new();
                for mut path in paths {
                    if !self.take(&mut path, &Resource::Pred(i), &operation, &[]) {
                        continue;
                    }
                    let Some(body) = self.body(&path, i, &operation) else {
                        continue;
                    };
                    // The body's predicates are of the children the encoder
                    // recorded, each of those of its part.
                    let body = if children.is_empty() {
                        body
                    } else {
                        let of = self.body_children(i, &body, children, parts);
                        let mut n = 0;
                        body.into_iter()
                            .map(|g| Guarded {
                                guard: g.guard,
                                resources: g
                                    .resources
                                    .into_iter()
                                    .map(|r| {
                                        let of = &of[n];
                                        n += 1;
                                        match r {
                                            Resource::Pred(j) => {
                                                Resource::Pred(self.with_node(j, Some(one_of(of))))
                                            }
                                            wand => wand,
                                        }
                                    })
                                    .collect(),
                            })
                            .collect()
                    };
                    out.extend(self.give_all(vec![path], &body, &operation));
                }
                out
            }
            Stmt::Rename { from, to } => paths
                .into_iter()
                .map(|mut path| {
                    let mut held = std::mem::take(&mut path.held);
                    self.rename(&mut held, from, to);
                    path.held = held;
                    let mut outer = std::mem::take(&mut path.outer);
                    self.rename(&mut outer, from, to);
                    path.outer = outer;
                    path
                })
                .collect(),
            Stmt::Transfer { from, to } => paths
                .into_iter()
                .map(|mut path| {
                    let mut held = std::mem::take(&mut path.held);
                    self.transfer(&mut held, from, to);
                    path.held = held;
                    path
                })
                .collect(),
            Stmt::Ignored(_) => {
                self.counts.ignored += 1;
                paths
            }
            Stmt::Inhale(g) => self.give_all(paths, g, "inhale"),
            Stmt::Exhale(g) => self.take_all(paths, g, "exhale"),
            Stmt::Call { method, pre, post } => {
                let operation = format!("call {method}");
                let paths = self.take_all(paths, pre, &operation);
                self.give_all(paths, post, &operation)
            }
            Stmt::Apply(w) => {
                let operation = format!("apply {}", ir.wands[*w].text);
                let mut out = Vec::new();
                for mut path in paths {
                    if !self.take(&mut path, &Resource::Wand(*w), &operation, &[]) {
                        continue;
                    }
                    let paths = self.take_all(vec![path], &ir.wands[*w].lhs, &operation);
                    out.extend(self.give_all(paths, &ir.wands[*w].rhs, &operation));
                }
                out
            }
            Stmt::Package { wand, script } => {
                let operation = format!("package {}", ir.wands[*wand].text);
                let mut out = Vec::new();
                for path in paths {
                    // The script runs on the left side, and takes from the
                    // outer state what that lacks; the rest of the outer
                    // state stays outside, what is left of the package's own
                    // state goes into the wand.
                    let mut inner = path.clone();
                    let mut outer = std::mem::take(&mut inner.held);
                    for (r, n) in std::mem::take(&mut inner.outer).0 {
                        for _ in 0..n {
                            outer.add(&r);
                        }
                    }
                    inner.outer = outer;
                    let inner = self.give_all(vec![inner], &ir.wands[*wand].lhs, &operation);
                    let inner = self.stmts(script, inner);
                    let inner = self.take_all(inner, &ir.wands[*wand].rhs, &operation);
                    let Some(first) = inner.first() else {
                        continue;
                    };
                    let mut path = path;
                    path.held = path.held.intersection(&first.outer);
                    self.give(&mut path, &Resource::Wand(*wand), &operation);
                    out.push(path);
                }
                out
            }
            Stmt::If { cond, then, els } => {
                let mut yes = Vec::new();
                let mut no = Vec::new();
                for path in paths {
                    let (y, n) = path.split(cond);
                    yes.extend(y);
                    no.extend(n);
                }
                let mut out = self.stmts(then, yes);
                out.extend(self.stmts(els, no));
                dedup(out)
            }
        }
    }

    fn run(&mut self) {
        let ir = self.ir;
        if ir.blocks.is_empty() {
            return;
        }
        let entry = Path {
            held: Held::default(),
            known: BTreeMap::new(),
            loops: Vec::new(),
            outer: Held::default(),
        };
        let mut entry = vec![entry];
        entry = self.give_all(entry, &ir.pre, "precondition");
        let mut todo: Vec<(BlockId, Path)> = entry.into_iter().map(|p| (0, p)).collect();
        // Paths that reach a block with the same resources and loops are
        // explored once: they differ only in the flags they know, which the
        // encoding sets on the edges just before it tests them.
        let mut visited: HashSet<(BlockId, Held, Vec<BlockId>)> = HashSet::new();
        let mut visits = 0;
        while let Some((b, path)) = todo.pop() {
            if !visited.insert((b, path.held.clone(), path.loops.clone())) {
                continue;
            }
            visits += 1;
            if visits > MAX_VISITS {
                self.block = ir.blocks[b].label.clone();
                self.report_text(
                    FindingKind::PathLimit,
                    format!("more than {MAX_VISITS} block visits"),
                    String::new(),
                );
                return;
            }
            let block = &ir.blocks[b];
            self.block = block.label.clone();
            self.context.clear();
            let mut paths = vec![path];
            if !block.invariants.is_empty() {
                // Entering a loop head checks its invariant; coming back to
                // it along a back edge only checks it again.
                let mut next = Vec::new();
                for path in paths {
                    let entered = path.loops.contains(&b);
                    let mut after = self.take_all(vec![path], &block.invariants, "loop invariant");
                    if entered {
                        continue;
                    }
                    for p in &mut after {
                        p.loops.push(b);
                    }
                    next.extend(self.give_all(after, &block.invariants, "loop invariant"));
                }
                paths = next;
            }
            let paths = self.stmts(&block.stmts, paths);
            for path in paths {
                match &block.terminator {
                    Terminator::Goto(t) => todo.push((*t, path)),
                    Terminator::GotoIf {
                        targets,
                        otherwise,
                        otherwise_stmts,
                    } => {
                        let mut rest = Some(path);
                        for (cond, t, stmts) in targets {
                            let Some(path) = rest.take() else { break };
                            let (yes, no) = path.split(cond);
                            if let Some(yes) = yes {
                                for p in self.stmts(stmts, vec![yes]) {
                                    todo.push((*t, p));
                                }
                            }
                            rest = no;
                        }
                        if let Some(path) = rest {
                            for p in self.stmts(otherwise_stmts, vec![path]) {
                                todo.push((*otherwise, p));
                            }
                        }
                    }
                    Terminator::Exit => {
                        self.take_all(vec![path], &ir.post, "postcondition");
                    }
                    Terminator::AssumeFalse => {}
                }
            }
        }
    }
}

fn dedup(paths: Vec<Path>) -> Vec<Path> {
    let mut seen = HashSet::new();
    paths
        .into_iter()
        .filter(|p| seen.insert(p.clone()))
        .collect()
}

/// The findings by kind, for a summary.
pub fn count(findings: &[Finding]) -> HashMap<FindingKind, usize> {
    let mut counts = HashMap::new();
    for f in findings {
        *counts.entry(f.kind).or_default() += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(ir: &mut IndirectPermissionIR, name: &str, key: &str) -> InstanceId {
        inst_of(ir, name, key, None)
    }

    fn inst_of(
        ir: &mut IndirectPermissionIR,
        name: &str,
        key: &str,
        node: Option<&str>,
    ) -> InstanceId {
        ir.intern(Instance {
            predicate: name.to_string(),
            args: vec![key.to_string(), "T".to_string(), "sel".to_string()],
            node: node.map(str::to_string),
        })
    }

    fn method(stmts: Vec<Stmt>) -> IndirectPermissionIR {
        IndirectPermissionIR {
            method: "m".to_string(),
            blocks: vec![Block {
                label: "start".to_string(),
                invariants: Vec::new(),
                stmts,
                terminator: Terminator::Exit,
            }],
            ..Default::default()
        }
    }

    fn kinds(ir: &IndirectPermissionIR) -> Vec<FindingKind> {
        check(ir).into_iter().map(|f| f.kind).collect()
    }

    fn fold(inst: InstanceId) -> Stmt {
        Stmt::Fold {
            inst,
            children: Vec::new(),
            parts: Vec::new(),
            body: None,
        }
    }

    fn unfold(inst: InstanceId) -> Stmt {
        Stmt::Unfold {
            inst,
            children: Vec::new(),
            parts: Vec::new(),
        }
    }

    fn held(rs: &[InstanceId]) -> Vec<Guarded> {
        vec![Guarded::always(rs.iter().map(|r| Resource::Pred(*r)).collect())]
    }

    #[test]
    fn unfold_then_fold_is_consistent() {
        let mut ir = method(Vec::new());
        let outer = inst(&mut ir, "p_A_ind", "k");
        let inner = inst(&mut ir, "p_B_ind", "k.f");
        ir.bodies.insert(outer, Body::Resources(held(&[inner])));
        ir.pre = held(&[outer]);
        ir.post = ir.pre.clone();
        ir.blocks[0].stmts = vec![unfold(outer), fold(outer)];
        assert_eq!(kinds(&ir), []);
    }

    #[test]
    fn unfold_of_missing_predicate() {
        let mut ir = method(Vec::new());
        let outer = inst(&mut ir, "p_A_ind", "k");
        ir.bodies.insert(outer, Body::Resources(Vec::new()));
        ir.blocks[0].stmts = vec![unfold(outer)];
        assert_eq!(kinds(&ir), [FindingKind::PermissionError]);
    }

    #[test]
    fn untagged_keys_must_be_equal() {
        // Without a node, the text is all there is: a key written
        // differently is a different predicate.
        let mut ir = method(Vec::new());
        let held_p = inst(&mut ir, "p_A_ind", "snap(_1p)");
        let wanted = inst(&mut ir, "p_A_ind", "old[l](snap(_1p))");
        ir.bodies.insert(wanted, Body::Resources(Vec::new()));
        ir.pre = held(&[held_p]);
        ir.blocks[0].stmts = vec![unfold(wanted)];
        let findings = check(&ir);
        assert_eq!(findings[0].kind, FindingKind::PermissionError);
        assert_eq!(findings[0].held.len(), 1);
    }

    #[test]
    fn same_node_with_other_key() {
        // The node says which predicate it is; the keys are not compared.
        let mut ir = method(Vec::new());
        let held_p = inst_of(&mut ir, "p_A_ind", "snap(_1p)", Some("x#0"));
        let other = inst_of(&mut ir, "p_A_ind", "snap(_2p)", Some("y#0"));
        let wanted = inst_of(&mut ir, "p_A_ind", "old[l](snap(_1p))", Some("x#0"));
        ir.bodies.insert(wanted, Body::Resources(Vec::new()));
        ir.pre = held(&[held_p, other]);
        ir.post = held(&[other]);
        ir.blocks[0].stmts = vec![unfold(wanted)];
        let report = check_report(&ir);
        assert_eq!(report.findings, []);
        assert_eq!(report.counts.by_node, 1);
    }

    #[test]
    fn other_node_is_missing() {
        let mut ir = method(Vec::new());
        let held_p = inst_of(&mut ir, "p_A_ind", "snap(_1p)", Some("y#0"));
        let wanted = inst_of(&mut ir, "p_A_ind", "snap(_1p)", Some("x#0"));
        ir.bodies.insert(wanted, Body::Resources(Vec::new()));
        ir.pre = held(&[held_p]);
        ir.blocks[0].stmts = vec![unfold(wanted)];
        assert_eq!(kinds(&ir), [FindingKind::PermissionError]);
    }

    #[test]
    fn body_predicates_get_the_children() {
        // Unfolding x's predicate gives the body to its children; the child
        // takes it, by its node, with its key written differently.
        let mut ir = method(Vec::new());
        let outer = inst_of(&mut ir, "p_A_ind", "k", Some("x#0"));
        let inner = inst(&mut ir, "p_B_ind", "f(k)");
        let child = inst_of(&mut ir, "p_B_ind", "old[l](f(k))", Some("*x#0"));
        ir.bodies.insert(outer, Body::Resources(held(&[inner])));
        ir.bodies.insert(child, Body::Resources(Vec::new()));
        ir.pre = held(&[outer]);
        ir.blocks[0].stmts = vec![
            Stmt::Unfold {
                inst: outer,
                children: vec!["*x".to_string()],
                parts: Vec::new(),
            },
            unfold(child),
        ];
        let report = check_report(&ir);
        assert_eq!(report.findings, []);
        assert_eq!(report.counts.by_children, 1);
    }

    #[test]
    fn rename_moves_the_predicates() {
        let mut ir = method(Vec::new());
        let before = inst_of(&mut ir, "p_A_ind", "k", Some("x#0"));
        let after = inst_of(&mut ir, "p_A_ind", "k", Some("x before l#0"));
        ir.bodies.insert(after, Body::Resources(Vec::new()));
        ir.pre = held(&[before]);
        ir.blocks[0].stmts = vec![
            Stmt::Rename {
                from: "x".to_string(),
                to: "x before l".to_string(),
            },
            unfold(after),
        ];
        assert_eq!(kinds(&ir), []);
    }

    #[test]
    fn transfer_moves_the_predicates() {
        // `_2 = move x`: x's predicate is _2's, at whatever position.
        let mut ir = method(Vec::new());
        let held_p = inst_of(&mut ir, "p_A_ind", "snap(_1p)", Some("x↓'a#0"));
        let wanted = inst_of(&mut ir, "p_A_ind", "snap(_2p)", Some("_2↓'a#1"));
        ir.bodies.insert(wanted, Body::Resources(Vec::new()));
        ir.pre = held(&[held_p]);
        ir.blocks[0].stmts = vec![
            Stmt::Transfer {
                from: vec!["x↓'a".to_string()],
                to: vec!["_2↓'a".to_string()],
            },
            unfold(wanted),
        ];
        assert_eq!(kinds(&ir), []);
    }

    #[test]
    fn body_predicates_go_to_their_part() {
        // Unfolding a pair gives the first field's predicate to `p.f`, the
        // second's to `p.g`, though they have the same shape; folding it back
        // takes each from its field.
        let mut ir = method(Vec::new());
        let pair = inst_of(&mut ir, "p_Pair_ind", "k", Some("p#0"));
        let f = inst(&mut ir, "p_R_ind", "k.0");
        let g = inst(&mut ir, "p_R_ind", "k.1");
        let g_new = inst_of(&mut ir, "p_R_ind", "new", Some("_3#0"));
        ir.bodies.insert(pair, Body::Resources(held(&[f, g])));
        ir.body_parts.insert(
            pair,
            vec![Some("field 0".to_string()), Some("field 1".to_string())],
        );
        ir.bodies.insert(g, Body::Resources(Vec::new()));
        ir.pre = held(&[pair, g_new]);
        let children = vec!["p.f".to_string(), "p.g".to_string()];
        let parts = vec!["field 0".to_string(), "field 1".to_string()];
        ir.blocks[0].stmts = vec![
            Stmt::Unfold {
                inst: pair,
                children: children.clone(),
                parts: parts.clone(),
            },
            // p.g's old value goes, its new value is _3's.
            Stmt::Exhale(vec![Guarded::always(vec![Resource::Pred(
                ir.instances.len(),
            )])]),
        ];
        // The exhale names p.g's old predicate by its node.
        let old_g = inst_of(&mut ir, "p_R_ind", "k.1", Some("p.g#0"));
        assert_eq!(old_g, ir.instances.len() - 1);
        ir.blocks[0].stmts.push(Stmt::Transfer {
            from: vec!["_3".to_string()],
            to: vec!["p.g".to_string()],
        });
        ir.blocks[0].stmts.push(Stmt::Fold {
            inst: pair,
            children,
            parts,
            body: None,
        });
        ir.post = held(&[pair]);
        let report = check_report(&ir);
        assert_eq!(report.findings, [], "{:?}", report.findings);
    }

    #[test]
    fn fold_without_body() {
        let mut ir = method(Vec::new());
        let outer = inst(&mut ir, "p_A_ind", "k");
        let inner = inst(&mut ir, "p_B_ind", "k.f");
        ir.bodies.insert(outer, Body::Resources(held(&[inner])));
        ir.blocks[0].stmts = vec![fold(outer)];
        assert_eq!(kinds(&ir), [FindingKind::PermissionError]);
    }

    #[test]
    fn abstract_unfold() {
        let mut ir = method(Vec::new());
        let p = inst(&mut ir, "p_Param_ind", "k");
        ir.bodies.insert(p, Body::Abstract);
        ir.pre = held(&[p]);
        ir.blocks[0].stmts = vec![unfold(p)];
        assert_eq!(kinds(&ir), [FindingKind::AbstractFoldOrUnfold]);
    }

    #[test]
    fn duplicate_inhale() {
        let mut ir = method(Vec::new());
        let p = inst(&mut ir, "p_A_ind", "k");
        ir.pre = held(&[p]);
        ir.blocks[0].stmts = vec![Stmt::Inhale(held(&[p]))];
        assert_eq!(kinds(&ir), [FindingKind::Duplicate]);
    }

    #[test]
    fn guarded_operations_follow_flags() {
        let mut ir = method(Vec::new());
        let p = inst(&mut ir, "p_A_ind", "k");
        ir.pre = held(&[p]);
        let flag = Cond::Var("f".to_string());
        // The exhale happens only if the flag is set, which it is not: the
        // second exhale is fine.
        ir.blocks[0].stmts = vec![
            Stmt::Assign {
                var: "f".to_string(),
                value: Cond::False,
            },
            Stmt::If {
                cond: flag,
                then: vec![Stmt::Exhale(held(&[p]))],
                els: Vec::new(),
            },
            Stmt::Exhale(held(&[p])),
        ];
        assert_eq!(kinds(&ir), []);
    }

    #[test]
    fn wands() {
        let mut ir = method(Vec::new());
        let a = inst(&mut ir, "p_A_ind", "a");
        let b = inst(&mut ir, "p_B_ind", "b");
        let w = ir.intern_wand(Wand {
            lhs: held(&[a]),
            rhs: held(&[b]),
            text: "A --* B".to_string(),
        });
        ir.pre = held(&[b]);
        ir.post = held(&[b]);
        // Packaging takes B from the state; applying the wand to A gives it
        // back.
        ir.blocks[0].stmts = vec![
            Stmt::Package {
                wand: w,
                script: Vec::new(),
            },
            Stmt::Inhale(held(&[a])),
            Stmt::Apply(w),
        ];
        assert_eq!(kinds(&ir), []);
    }

    #[test]
    fn round_trip() {
        let mut ir = method(vec![Stmt::Note("hi".to_string())]);
        let p = inst_of(&mut ir, "p_A_ind", "k", Some("x#0"));
        ir.bodies.insert(p, Body::Abstract);
        ir.blocks[0].stmts.push(Stmt::Unfold {
            inst: p,
            children: vec!["*x".to_string()],
            parts: vec!["referent".to_string()],
        });
        let json = ir.to_json();
        assert_eq!(IndirectPermissionIR::from_json(&json).unwrap(), ir);
    }
}
