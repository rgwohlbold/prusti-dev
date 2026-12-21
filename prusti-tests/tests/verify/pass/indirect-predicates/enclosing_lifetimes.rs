//@ known-failure
// Types whose fields enclose fewer positions than the type itself, and types
// in which the enclosed lifetime comes first. Writes through the enclosed
// references must be given back when the borrows expire.
//
// Most callers fail with insufficient permission, as do `write_n`,
// `write_outer` and `write_d`; the program of
// `field_with_fewer_enclosing_positions_behind_reference` is ill-typed.

use prusti_contracts::*;

struct A<'a, 'b>(&'a mut i32, &'b mut i32);

// `'a` encloses `'b` in `B`, but not in its field `A`.
struct B<'a, 'b>(A<'a, 'b>, &'a mut &'b mut i32);

#[ensures(*b.0.0 == 1 && *b.0.1 == 2 && **b.1 == 3)]
fn write_b<'a, 'b>(b: &mut B<'a, 'b>) {
    *b.0.0 = 1;
    *b.0.1 = 2;
    **b.1 = 3;
}

fn field_with_fewer_enclosing_positions() {
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut rz = &mut z;
    let mut b = B(A(&mut x, &mut y), &mut rz);
    write_b(&mut b);
    assert!(*b.0.1 == 2);
    *b.0.1 = 4;
    assert!(x == 1 && y == 4 && z == 3);
}

// The enclosed lifetime comes first.
struct N<'b, 'a>(&'a mut &'b mut i32);

#[ensures(**n.0 == 5)]
fn write_n<'b, 'a>(n: N<'b, 'a>) {
    **n.0 = 5;
}

fn enclosed_lifetime_first() {
    let mut x = 0;
    let mut rx = &mut x;
    write_n(N(&mut rx));
    assert!(x == 5);
}

// A recursive field type with fewer enclosing positions than `Outer`.
struct List<'a, 'b> {
    v: &'b mut i32,
    next: Option<Box<List<'a, 'b>>>,
    r: &'a mut i32,
}

struct Outer<'a, 'b>(List<'a, 'b>, &'a mut &'b mut i32);

#[ensures(*o.0.v == 1 && **o.1 == 2)]
fn write_outer<'a, 'b>(o: &mut Outer<'a, 'b>) {
    *o.0.v = 1;
    **o.1 = 2;
}

fn recursive_field_with_fewer_enclosing_positions() {
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut ry = &mut y;
    let mut o = Outer(List { v: &mut x, next: None, r: &mut z }, &mut ry);
    write_outer(&mut o);
    assert!(x == 1 && y == 2);
}

// Following `List`'s predicate for `'b` into the next element.
fn recursive_field_into_next() {
    let (mut x, mut y, mut z, mut w) = (0, 0, 0, 0);
    let mut rw = &mut w;
    let next = List { v: &mut y, next: None, r: &mut z };
    let mut o = Outer(List { v: &mut x, next: Some(Box::new(next)), r: &mut 0 }, &mut rw);
    if let Some(n) = &mut o.0.next {
        *n.v = 4;
    }
    assert!(y == 4);
}

// `'y` encloses `'z` in `C` but not in `F`, and lies behind `'x` in both.
struct F<'x, 'y, 'z>(&'x mut (&'y mut i32, &'z mut i32));
struct C<'x, 'y, 'z>(F<'x, 'y, 'z>, &'y mut &'z mut i32);

#[ensures(*(c.0).0.0 == 1 && *(c.0).0.1 == 2)]
fn write_c<'x, 'y, 'z>(c: &mut C<'x, 'y, 'z>) {
    *(c.0).0.0 = 1;
    *(c.0).0.1 = 2;
}

fn field_with_fewer_enclosing_positions_behind_reference() {
    let (mut a, mut b, mut d) = (0, 0, 0);
    let mut pair = (&mut a, &mut b);
    let mut rd = &mut d;
    let mut c = C(F(&mut pair), &mut rd);
    write_c(&mut c);
    assert!(*pair.0 == 1 && *pair.1 == 2);
    assert!(a == 1 && b == 2);
}

// `'l` encloses `T` in `D`, but not in the tuple.
struct D<'l, T> {
    c: &'l mut T,
    d: (&'l mut i32, T),
}

#[ensures(**d.c == 1 && *d.d.0 == 2 && *d.d.1 == 3)]
fn write_d<'l, 'm>(d: &mut D<'l, &'m mut i32>) {
    **d.c = 1;
    *d.d.0 = 2;
    *d.d.1 = 3;
}

fn type_param_field_with_fewer_enclosing_positions() {
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut rx = &mut x;
    let mut d = D { c: &mut rx, d: (&mut y, &mut z) };
    write_d(&mut d);
    assert!(x == 1 && y == 2 && z == 3);
}

fn main() {}
