// A closure that captures a `&mut`: the closure's type has no lifetime
// position for the capture, so the capture's inner predicates are folded
// under its deep snapshot.
use prusti_contracts::*;

fn generic<G: FnMut()>(mut g: G) {
    let mut c = || g();
    c();
    c();
}

fn concrete() {
    let mut x = 0i32;
    let mut c = || x += 1;
    c();
    c();
    prusti_assert!(x == 2);
}

fn main() {}
