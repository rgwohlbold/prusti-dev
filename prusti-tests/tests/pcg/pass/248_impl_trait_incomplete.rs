// Borrows inside `x` flow into the returned `impl Debug`, whose hidden type is
// `T`. The PCG does not look at hidden types, so it cannot tell that
// `RegionsIn(T)` outlives `RegionsIn(impl Debug)` and the edge is missing.
// This test documents that incompleteness.
fn f<T: std::fmt::Debug>(x: T) -> impl std::fmt::Debug {
    x
}

fn main() {}
