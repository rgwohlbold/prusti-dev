use prusti_contracts::*;

#[panics]
fn fail() -> ! {
    panic!()
}

fn unreachable_call(x: u32) {
    if x > 5 && x < 5 {
        fail()
    }
}

fn reachable_call(x: u32) {
    if x > 5 {
        fail() //~ ERROR: precondition might not hold
    }
}

fn main() {}
