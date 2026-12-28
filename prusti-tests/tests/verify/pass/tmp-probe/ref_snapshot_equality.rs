// Temporary probe for PR 55 CI only: which of these equalities verify.
use prusti_contracts::*;

#[ensures(result === r)]
fn id<'a>(r: &'a u32) -> &'a u32 { r }

fn local_snap_eq() {
    let x = 5u32;
    let y = &x;
    prusti_assert!(y === &x);
}

fn local_eq() {
    let x = 5u32;
    let y = &x;
    prusti_assert!(y == &x);
}

fn call_snap_eq() {
    let x = 5u32;
    let y = id(&x);
    prusti_assert!(y === &x);
}

fn call_eq() {
    let x = 5u32;
    let y = id(&x);
    prusti_assert!(y == &x);
}

fn local_deref_eq() {
    let x = 5u32;
    let y = &x;
    prusti_assert!(*y == x);
}

fn ghost_local() {
    let x = 5u32;
    let g = Ghost::new(&x);
    prusti_assert!(g == Ghost::new(&x));
}

fn main() {}
