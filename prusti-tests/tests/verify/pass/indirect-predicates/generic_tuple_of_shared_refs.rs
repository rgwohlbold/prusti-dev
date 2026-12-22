// Values of a generic struct with a lifetime parameter are fields of tuples
// and of the same struct, whose type parameters they instantiate, and go
// through generic functions. Each such field casts the indirect predicates of
// its type to and from those of the type parameter.

use prusti_contracts::*;

#[derive(Clone, Copy)]
struct Q<'a, T> {
    r: &'a T,
    t: T,
}

#[trusted]
#[ensures(result.0 === x.0 && result.1 === x.1)]
fn pass<A, B>(x: (A, B)) -> (A, B) {
    x
}

fn nested_in_tuples() {
    let b = true;
    let q = Q { r: &b, t: b };
    let t = pass((q, (q, Q { r: &q, t: q })));
    assert!(*t.0.r && t.0.t);
    assert!(*t.1 .1.r.r && t.1 .1.t.t);
    let u = pass((t.1, t.0));
    assert!(*u.0 .0.r);
    assert!(u.1.t);
}

fn nested_in_struct() {
    let a = (true, 'c');
    let q = Q { r: &a, t: a };
    let n = Q { r: &q, t: q };
    let c = n;
    let (d, e) = (c, c);
    assert!(d.r.r.0 && d.t.t.0);
    assert!(e.r.t.1 == 'c');
}

fn main() {}
