// A `Ghost` in executable code of a value with lifetimes must be `Copy`: its
// predicates are copied into the `Ghost`, which can itself be copied.
use prusti_contracts::*;

fn generic_non_copy<T>(x: T) -> Ghost<T> {
    Ghost::new(x) //~ ERROR: a `Ghost` of the non-`Copy` type `T`, which has lifetimes
}

fn mutable_reference(x: &mut u32) -> Ghost<&mut u32> {
    Ghost::new(x) //~ ERROR: a `Ghost` of the non-`Copy` type `&mut u32`, which has lifetimes
}

// A value without lifetimes needs no predicates, `Copy` or not.
fn without_lifetimes(v: Vec<u32>) -> Ghost<Vec<u32>> {
    Ghost::new(v)
}

fn main() {}
