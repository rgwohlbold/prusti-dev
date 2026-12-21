// A reference field of a struct is passed to a function that returns it; the
// borrowed place is read after the result is written through and dies.
use prusti_contracts::*;

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

#[ensures(*result == old(*x))]
#[after_expiry(*x == before_expiry(*result))]
fn id_mut<'a>(x: &'a mut i32) -> &'a mut i32 {
    x
}

fn through_call() {
    let mut a = 1;
    let mut b = 2;
    let p = Pair {
        left: &mut a,
        right: &mut b,
    };
    let r = id_mut(p.left);
    *r = 11;
    assert!(a == 11);
}

fn main() {}
