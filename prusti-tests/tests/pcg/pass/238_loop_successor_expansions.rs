//@ known-failure
// Successor actions must prepare borrowed-place expansions on initial loop
// entry and on backedges, while reusing expansions that already exist.

struct Pair {
    first: i32,
    second: i32,
}

struct Outer {
    pair: Pair,
}

struct RefPair<'a> {
    first: &'a i32,
    second: i32,
}

fn borrowed_field(pair: &mut Pair, run: bool) {
    while run {
        std::hint::black_box(&pair.first);
    }
}

fn conditional_entry(pair: &mut Pair, enter: bool, run: bool) {
    // The entry actions omit the branch choice being taken. The backedge
    // retains that outer choice, but does not depend on choices inside the loop.
    // Borrow edges created inside the loop retain the outer branch choice.
    if enter {
        while run {
            std::hint::black_box(&pair.first);
        }
    }
}

fn nested_fields(outer: &mut Outer, run: bool) {
    while run {
        std::hint::black_box(&outer.pair.first);
    }
}

fn existing_expansions(pair: &mut Pair, run: bool) {
    let hold = &pair.first;
    while run {
        std::hint::black_box(hold);
        std::hint::black_box(&pair.first);
    }
}

fn reference_field(pair: &RefPair<'_>, run: bool) {
    while run {
        std::hint::black_box(&*pair.first);
    }
}

fn main() {}
