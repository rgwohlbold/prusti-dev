//@ known-failure

// A caller passes a mutable reference to a local that holds references to a
// function whose contract speaks about what is behind them. After the call, the
// caller knows what is behind the local's references and the values of plain
// fields next to them.
use prusti_contracts::*;

#[ensures(**x == old(**x) + 1)]
fn bump_inner<'a, 'b>(x: &'a mut &'b mut i32) {
    **x += 1;
}

// The contract of `bump_inner` speaks about the value behind `*x` after the
// call, but not about where `*x` points: the callee may replace it by another
// reference, e.g. to a leaked box. So the caller knows `*r`, while `v` can be
// read but its value is not known.
fn nested_reference() {
    let mut v = 1;
    let mut r = &mut v;
    bump_inner(&mut r);
    assert!(*r == 2);
    let _w = v;
}

// The same reference passed to two calls in turn.
fn two_calls() {
    let mut v = 1;
    let mut r = &mut v;
    let rr = &mut r;
    bump_inner(rr);
    bump_inner(rr);
    assert!(**rr == 3);
    let _w = v;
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
