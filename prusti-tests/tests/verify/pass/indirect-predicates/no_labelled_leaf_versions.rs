//@ known-failure
// An earlier version of a lifetime projection (one with a location label) is
// never a leaf: once the edges out of it are gone, what it passed on has come
// back to its place, and the PCG removes its label.

struct Foo<T> {
    f: T,
}

// Writing through `foo.f` expands `foo`. The aggregate edge from `_3` is
// removed only after `foo` is collapsed, which makes the future version of
// `foo`'s projection current, and after the earlier version it leads into has
// become the latest version of `foo`'s value, which is dead by then.
fn aggregate_into_expanded_place() {
    let mut a = 1;
    let foo = Foo { f: &mut a };
    *foo.f = 2;
}

// Dereferencing `y` labels its own lifetime projection, which `*y` has no
// projection of; collapsing `*y` removes the label, although `*y` contains
// other lifetimes.
fn own_lifetime_of_dereferenced_reference<'b, 'c>(y: &'b mut &'c mut i32, z: &'c mut i32) {
    *y = z;
}

// `Option::take` returns nothing of the reference's own lifetime, so no edge
// of the call leads out of its version before the call.
fn argument_without_call_edge(o: &mut Option<i32>) -> Option<i32> {
    o.take()
}

fn main() {}
