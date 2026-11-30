struct Pair<'b> {
    f: &'b mut i32,
    g: &'b mut i32,
}

fn write_g<'b>(mut p: Pair<'b>, r: &'b mut i32) -> Pair<'b> {
    // Writing `p.g` first expands `p`. The expansion's `p.g↓'b` holds the
    // contents the write replaces, so it is labelled, and the assigned borrow
    // flows into a new, current `p.g↓'b`.
    p.g = r;
    p
}

fn main() {}
