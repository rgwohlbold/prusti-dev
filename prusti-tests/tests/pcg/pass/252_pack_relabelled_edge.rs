struct Pair<'b> {
    f: &'b mut i32,
    g: &'b mut i32,
}

fn set<'a, 'b>(x: &'a mut Pair<'b>) {
    // Removing the deref edge `{x} -> {*x}` labels `*x`, which renames the
    // expansion of `*x`'s lifetime projection. The leaves are identified again
    // after each removal, so the expansion is removed once, under one name.
    *x.f = 1;
}

fn main() {}
