//@ known-failure
//! Regression test: to obtain read capability for `f`, the PCG must not
//! collapse `f`, because `f.x` is blocked by a shared borrow. Instead, the
//! expansion of `f` is downgraded to read capability.

struct Foo {
    x: u32,
    y: bool,
}

fn client() {
    let mut f = Foo { x: 0, y: false };
    let x_ref = &f.x;
    f.y = false;
    let f_ref = &f;
    let j = *x_ref;
}

/// The same situation for a place reached through a mutable reference. Here
/// the expansion of `*p` lives in the borrow PCG rather than the owned PCG,
/// and therefore a different mechanism keeps it in place: the expansion edge
/// is not a leaf while `(*p).x` is blocked, and re-expanding `*p` for read
/// downgrades `(*p).y`.
fn client_reborrow(p: &mut Foo) {
    let x_ref = &p.x;
    p.y = false;
    let f_ref = &*p;
    let j = *x_ref;
}

fn main() {}
