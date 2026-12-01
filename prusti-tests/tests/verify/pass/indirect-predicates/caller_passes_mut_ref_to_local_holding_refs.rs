// A caller passes a mutable reference to a local that holds references to a
// function whose contract speaks about what is behind them. The callee's side
// verifies; the caller loses the values: after the call, neither the place the
// local borrows from nor a plain field next to the reference can be read.
use prusti_contracts::*;

#[ensures(**x == old(**x) + 1)]
fn bump_inner<'a, 'b>(x: &'a mut &'b mut i32) {
    **x += 1;
}

fn nested_reference() {
    let mut v = 1;
    let mut r = &mut v;
    bump_inner(&mut r);
    assert!(v == 2);
}

// The same reference passed to two calls in turn: the second call's
// precondition does not get the inner reference's predicates back.
fn two_calls() {
    let mut v = 1;
    let mut r = &mut v;
    let rr = &mut r;
    bump_inner(rr);
    bump_inner(rr);
    assert!(v == 3);
}

struct Counter<'a> {
    hits: u32,
    target: &'a mut i32,
}

#[ensures(c.hits == old(c.hits) + 1)]
#[ensures(*c.target == old(*c.target) + 1)]
fn hit<'a, 'b>(c: &'a mut Counter<'b>) {
    c.hits += 1;
    *c.target += 1;
}

fn struct_holding_reference() {
    let mut t = 10;
    let mut c = Counter {
        hits: 0,
        target: &mut t,
    };
    hit(&mut c);
    assert!(c.hits == 1);
}

fn main() {}
