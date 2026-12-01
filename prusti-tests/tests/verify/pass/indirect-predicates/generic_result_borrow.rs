// A generic function returning a mutable reference to a type parameter, with a
// contract relating the result to the argument. The type parameter may itself
// contain borrows, which the result's would then have to expire separately
// from.
use prusti_contracts::*;

#[ensures(*result === old(*x))]
fn id_ref<'a, T: Copy>(x: &'a mut T) -> &'a mut T {
    x
}

fn caller() {
    let mut a = 1;
    let r = id_ref(&mut a);
    *r = 4;
}

fn main() {}
