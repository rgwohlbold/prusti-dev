// A reference whose lifetime projections are dead is weakened only once it is
// no longer dereferenced: `x` must not be weakened while `{x} -> {*x}` is still
// in the graph, but once after it has been removed.
fn write_inner<'a, 'b>(x: &'a mut &'b mut i32) {
    **x = 5;
}

fn main() {}
