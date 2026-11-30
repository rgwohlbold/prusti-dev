# Where the fold/unfold bugs come from

This note classifies the indirect-predicate permission failures that Viper
confirms, by comparing the encoder's operations with the PCG's graph. The
goal is to decide how the encoder should derive folds and unfolds from the
PCG.

## The question

The encoder translates the PCG's actions one by one: each edge kind,
combined with whether it is added or removed, has a hand-written rule for
the folds, unfolds, packages and applies it emits. The invariant it should
keep is that **the predicates held are exactly those of the non-future leaf
lifetime-projection nodes** of the PCG. Nothing enforces that invariant; it
only holds if every rule is right. In practice the confirmed failures
spread over about 50 different pairs of (operation, PCG action before it).

There are three ways to derive the operations:

1. **Follow the action list, in order.** Each action is translated on its
   own; the PCG's order must already be a valid permission sequence.
2. **Translate the actions, then reorder them** within a PCG point, so that
   an operation that produces a node's predicate comes before one that
   consumes it.
3. **Derive the operations from the two graphs**, before and after a point:
   find the folds, unfolds and transfers that take the held leaves to the
   new leaves, using the graph's edges and the PCG's renames.

Each option fixes a different kind of bug, so the classification below
sorts the failures by kind.

## Method

The encoder writes the IndirectPermissionIR next to the VIR (set
`INDIRECT_PERMISSION_IR=<dir>`). For the classification it also records, at
the start of each **PCG point** (a phase of a statement, or a control-flow
edge), a `Point` statement holding the PCG's state before and after the
point's actions:

- the lifetime-projection nodes with own predicates that no edge blocks
  (the leaves);
- the blocked nodes, each with the edges that block it;
- the places with an exclusive, read or shallow-exclusive capability. A
  current node of such a place that is not in the graph is a leaf too.

The checker runs every path of the method as Viper would and stops a path
at its first missing permission. For each missing predicate it records a
`class` in `findings.jsonl`. The rules are tried in this order:

| Class | Rule |
|---|---|
| `a: produced later at the same point` | An operation after the failing one, before the end of the point, produces a predicate of the node. Reordering would fix it. |
| `naming: held under the place's unlabelled name` | A predicate of the node is held under the name of the place before the PCG labelled it (`P↓r` for `P before L↓r`). The IR lacks a rename; this is not a disagreement with the graph. |
| `c: future node` | The node is a future node. |
| `b: leaf before the point` | The node (under its name before the point's renames) was a leaf before the point. |
| `b: new leaf at the point` | It was not in the graph before and is a leaf after. |
| `b: unblocked at the point` | It was blocked before and is a leaf after. |
| `b: unblocked at the point, then dropped from the graph` | It was blocked before and is gone after. |
| `b: blocked by other edges after the point (a leaf in between)` | It is blocked before and after, by different edges. |
| `c: blocked throughout the point` | It is blocked before and after, by the same edges. |
| `c: added to the graph blocked at the point` | It was not in the graph before and is blocked after. |
| `c: ...` (other) | Not in the graph; its place is expanded, labelled, or has no capability. |

In short, **a** is an ordering bug, **b** means the PCG had the node as a
leaf at that point but the encoder did not hold its predicate, and **c**
means the PCG's graph does not have the node as a leaf. For class b, the
detail also says whether the predicate was ever held on that path, or which
earlier operation took it.

## Results

The corpus is the 77 files where Viper reports an indirect-predicate error
(58 from the PCG test files, 19 from the Prusti test suite); 76 of them have
a method with a missing predicate. The table counts the **first** missing
predicate on each method's failing path, since later ones may be
consequences of it.

| Class | Methods | Files |
|---|---:|---:|
| **a**: produced later at the same point | 6 | 6 |
| **b**: a leaf in the PCG, not held by the encoder | 109 | 64 |
| **c**: not a leaf in the PCG's graph | 25 | 15 |
| naming: held under the unlabelled name | 4 | 4 |
| unclassified: no node recorded (merges, loop invariants), or a wand | 16 | 13 |
| **Total** | **160** | **76** |

Class b in detail:

| By the node's state | Methods | Files |
|---|---:|---:|
| leaf before the point | 49 | 38 |
| blocked by other edges after the point (a leaf in between) | 27 | 23 |
| unblocked at the point, then dropped from the graph | 22 | 17 |
| unblocked at the point | 8 | 7 |
| new leaf at the point | 3 | 3 |

| By the predicate's history on the path | Methods | Files |
|---|---:|---:|
| never held | 71 | 47 |
| held, then taken by an earlier operation | 38 | 24 |
| ・by a fold | 12 | 9 |
| ・by an unfold | 12 | 7 |
| ・by a transfer | 8 | 8 |
| ・by an apply, rename, call or package | 6 | 5 |

Class c in detail: blocked throughout the point (15 methods, 9 files), added
to the graph blocked (5, 4), not in the graph with a place without
capability (5, 4).

## What this means

- **Reordering, option (2), would fix almost nothing.** All six class-a
  cases are calls whose node tag is a whole place (`∈ P↓*`). The later
  producer the lookahead finds is the call's own merge or split adjustment,
  which cannot move before the call. There are essentially no real ordering
  bugs.
- **Most failures are on the encoder's side.** In 109 of 160 methods the
  graph had the node as a leaf at that point, but the encoder did not hold
  its predicate:
  - In 71, the encoder never produced it on that path. Typical cases are
    nodes created by labels, contract positions (e.g. the unblocked
    positions behind a blocked reference, as in `069`), and lenders whose
    borrow expired without their contents coming back.
  - In 38, another operation took it first: a fold of the parent, an
    unfold, a transfer to a borrower, or a wand apply. The predicate was
    spent twice.
- **Disagreements with the graph are a minority** (25 methods). Most are
  packages whose side is tagged with a whole place, closure captures such
  as `(*_1).0`, and aggregates. They may be PCG bugs, or the encoder asking
  for the wrong node; they have not been examined one by one.

So the PCG's graph is mostly right at the level of points, and the long
tail comes from translating its actions. This favours option (3): a planner
that works from the graph never spends a predicate that the target state
still needs (the "taken earlier" cases), and it has to produce every new
leaf (the "never held" cases).

## A planner for option (3)

The planning looks mostly deterministic rather than a search. For each
point, diff the edges of the graph before and after it, after applying the
PCG's renames:

- A **removed** edge returns predicates to the nodes it blocked. An
  expansion or aggregate folds the children (or parts) into the base, from
  the bottom up; a borrow or flow edge gives the contents back from the
  borrower.
- An **added** edge passes predicates from the nodes it blocks to the nodes
  that block it. An expansion unfolds the base into its children, from the
  top down.

The graph is acyclic, so its order fixes the order of the operations, and
the action list is no longer needed. The Viper-specific parts stay as they
are: casts between the generic and concrete forms, wands at calls and
loops, and keys. The hard part is edge kinds whose meaning for predicates is
ambiguous, mainly flow edges and future edges; the "taken by a transfer"
cases come from there. A first prototype should cover expansions and
aggregates, where the meaning is unambiguous, and use the checker to
compare it with the current encoder.

## Caveats

- States are compared only before and after a whole point, not after each
  action. A node that is unblocked and blocked again within a point is
  recognised only by its blocking edges changing.
- Tags that cover a whole place (`∈ P↓*`) are coarse, both for the
  lookahead and for the leaf test.
- A node the PCG labels without an action the encoder records as a rename
  is matched under its unlabelled name, as a fallback.
- Twelve files have encoder crashes or specification errors in some
  methods; their other methods are included.

## Reproducing

Build with `./x.py build`, then run each file in encode-only mode with the
IR enabled:

```bash
INDIRECT_PERMISSION_IR=<out>/<name> PRUSTI_VERIFY_MODE=encode-only PRUSTI_CHECK_OVERFLOWS=false PRUSTI_QUIET=true target/debug/prusti-rustc --edition=2021 --crate-type lib <file.rs>
```

Each `<out>/<name>/findings.jsonl` has one line per method; each
`PermissionError` finding has a `class` with a `kind` and a `detail`. To
count the first missing predicate of each method by class:

```python
import json, glob, collections, sys
count, files = collections.Counter(), collections.defaultdict(set)
for p in glob.glob(sys.argv[1] + '/*/findings.jsonl'):
    for line in open(p):
        r = json.loads(line)
        fs = [f for f in r['findings'] if f['kind'] == 'PermissionError']
        if fs:
            k = (fs[0].get('class') or {}).get('kind', '(none)')
            count[k] += 1
            files[k].add(p)
for k, n in count.most_common():
    print(f'{n:4} methods {len(files[k]):3} files  {k}')
```
