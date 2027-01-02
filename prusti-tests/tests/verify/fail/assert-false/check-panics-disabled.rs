//@ compile-flags: -Pcheck_panics=false
use prusti_contracts::*;

fn f(b: bool) {
    if b {
        panic!()
    }
    prusti_assert!(false); //~ ERROR: the asserted expression might not hold
}

#[trusted]
#[requires(x > 0)]
fn exit(x: i32) -> ! {
    std::process::exit(x)
}

fn calls_exit() {
    exit(-1) //~ ERROR: precondition might not hold
}

/// Only the precondition that `#[panics]` stands for is not checked.
#[panics]
#[requires(x > 0)]
fn fail(x: i32) -> ! {
    panic!()
}

fn calls_fail() {
    fail(1)
}

fn calls_fail_wrongly() {
    fail(-1) //~ ERROR: precondition might not hold
}

fn main() {}
