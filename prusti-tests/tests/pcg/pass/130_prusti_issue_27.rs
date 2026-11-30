#![feature(box_patterns)]

struct List {
    next: Option<Box<List>>,
}

fn len(head: &List) -> usize {
    // For the FakeRead, the expansion should happen in PreOperands
    match head.next {
        None => 1,
        Some(box ref tail) => 1,
    }
}

fn main() {}
