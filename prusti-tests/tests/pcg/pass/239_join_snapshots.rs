#![feature(box_patterns)]

struct Node {
    next: Option<Box<Node>>,
}

fn snapshot_before_join_weakening(mut node: Node) {

    // We use after bb4 instead of before bb5 because Prusti can refer to the version of `x` after bb4:
    // before bb5, the weaken has already occurred and x is inaccessible.
    let mut x = &mut node;
    x = match x.next {
        Some(box ref mut next) => next,
        None => x,
    };
    x.next = None;
}

enum Next {
    Left(Box<BranchNode>),
    Right(Box<BranchNode>),
    None,
}

struct BranchNode {
    next: Next,
}

fn snapshots_from_multiple_predecessors(mut node: BranchNode) {
    // Each borrowed arm must retain its own snapshot and branch condition.
    let mut x = &mut node;
    x = match x.next {
        Next::Left(box ref mut next) => next,
        Next::Right(box ref mut next) => next,
        Next::None => {
            // Move x through a tuple to prevent an implicit reborrow.
            let moved = (x,);
            moved.0
        }
    };
    x.next = Next::None;
}

fn main() {}
