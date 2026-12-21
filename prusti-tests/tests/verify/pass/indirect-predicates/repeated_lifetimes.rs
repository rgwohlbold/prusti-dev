//@ known-failure
// Types in which a lifetime or a type parameter occurs more than once, and a
// `'static` reference next to a borrowed one.
//
// The callers fail with insufficient permission, as does `write_static`, and
// the PCG panics on `static_mutable_reference`.

use prusti_contracts::*;

struct Three<'x, 'y, 'z>(&'x mut i32, &'y mut i32, &'z mut i32);

// `'a` occurs at positions 0 and 2 of `Three`, with `'b` in between.
struct S<'a, 'b> {
    f: Three<'a, 'b, 'a>,
}

#[ensures(*s.f.0 == 1 && *s.f.1 == 2 && *s.f.2 == 3)]
fn write_three<'a, 'b>(s: &mut S<'a, 'b>) {
    *s.f.0 = 1;
    *s.f.1 = 2;
    *s.f.2 = 3;
}

fn duplicate_lifetimes() {
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut s = S { f: Three(&mut x, &mut y, &mut z) };
    write_three(&mut s);
    assert!(x == 1 && y == 2 && z == 3);
}

// `T` occurs twice, with `U` in between.
struct Twice<T, U> {
    f: (T, U, T),
}

#[ensures(*t.f.0 == 1 && *t.f.1 == 2 && *t.f.2 == 3)]
fn write_twice<'a, 'b>(t: &mut Twice<&'a mut i32, &'b mut i32>) {
    *t.f.0 = 1;
    *t.f.1 = 2;
    *t.f.2 = 3;
}

fn duplicate_type_params() {
    let (mut x, mut y, mut z) = (0, 0, 0);
    let mut t = Twice { f: (&mut x, &mut y, &mut z) };
    write_twice(&mut t);
    assert!(x == 1 && y == 2 && z == 3);
}

// The inner reference has the lifetime of the outer one.
struct E<'a>(&'a mut &'a mut i32);

#[ensures(**e.0 == 4)]
fn write_same_lifetime<'a>(e: E<'a>) {
    **e.0 = 4;
}

fn nested_mutable_references_same_lifetime() {
    let mut x = 0;
    let mut rx = &mut x;
    write_same_lifetime(E(&mut rx));
    assert!(x == 4);
}

// `'static` is not a position of `Static`.
struct Static<'a> {
    s: &'static mut i32,
    t: &'a mut i32,
}

#[ensures(*s.s == 1 && *s.t == 2)]
fn write_static<'a>(s: &mut Static<'a>) {
    *s.s = 1;
    *s.t = 2;
}

fn static_mutable_reference(r: &'static mut i32) {
    let mut y = 0;
    let mut s = Static { s: r, t: &mut y };
    write_static(&mut s);
    assert!(*s.s == 1);
    assert!(y == 2);
}

fn main() {}
