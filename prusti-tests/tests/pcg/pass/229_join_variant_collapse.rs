struct A(u32);
struct B {
    f: A,
    g: A,
}
enum E {
    V(B),
    N,
}

// A join of a path that partially moved out of an enum variant with a path
// that left the local packed must announce, on the deep path's edge, the
// weakens of the still-exclusive leaves and the collapse chain back up to
// the local; the local stays live so nothing collapses it earlier.
fn repro(mut x: E, y: E) {
    if let E::V(B { f: z, .. }) = x {}
    x = y;
}

fn main() {}
