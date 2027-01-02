//@ compile-flags: -Pcheck_panics=false
use prusti_contracts::*;

#[panics]
#[requires(x > 0)]
fn fail(x: i32) -> ! {
    panic!()
}

fn other_preconditions_are_checked() {
    fail(-1) //~ ERROR: precondition might not hold
}

fn only_the_panicking_path_ends(b: bool) {
    if b {
        fail(1)
    }
    prusti_assert!(false); //~ ERROR: the asserted expression might not hold
}

fn runtime_checks_are_assumed(a: &[u32], i: usize, x: u32) {
    let _ = a[i] / x;
    let _ = a[i] % x;
}

fn overflows_are_checked(a: u32, b: u32) -> u32 {
    a + b //~ ERROR: attempt to add with overflow
}

fn main() {}
