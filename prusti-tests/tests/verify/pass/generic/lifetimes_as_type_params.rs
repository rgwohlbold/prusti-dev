//@ known-failure

// Types with lifetimes passed as type parameters: their predicates are merged
// into the predicate of the parameter, and split again on return.
//
// The calls fail with insufficient permission; `reborrow_param` is not
// supported (the referent's lifetimes and the reborrow expire separately), and
// the actions of a PCG phase in `block_after_type_param` wait for each other.

fn identity<T>(t: T) -> T {
    t
}

struct N<'b, 'a>(&'a mut &'b mut i32);

fn nested_reference_as_param() {
    let mut x = 0;
    let mut rx = &mut x;
    let n = identity(N(&mut rx));
    **n.0 = 1;
    assert!(x == 1);
}

struct A<'a, 'b>(&'a mut i32, &'b mut i32);

fn unrelated_positions_as_param() {
    let (mut x, mut y) = (0, 0);
    let a = identity(A(&mut x, &mut y));
    *a.0 = 1;
    *a.1 = 2;
    assert!(x == 1 && y == 2);
}

fn generic_reference_as_param<'a, U>(r: &'a mut U, v: U) {
    let r = identity(r);
    *r = v;
}

struct List<'a, 'b> {
    v: &'b mut i32,
    next: Option<Box<List<'a, 'b>>>,
    r: &'a mut i32,
}

fn recursive_type_in_option() {
    let (mut x, mut z) = (0, 0);
    let mut l = Box::new(List { v: &mut x, next: None, r: &mut z });
    let o = identity(Some(&mut l));
    if let Some(l) = o {
        *l.v = 5;
    }
    assert!(x == 5);
}

// A reborrow returned from a function generic in the referent (not supported
// yet): passing `&'a mut &'b mut T` as `&'c mut U` merges `'b` and `T`.
fn reborrow_param<'c, U>(x: &'c mut U) -> &'c mut U {
    x
}

fn generic_nested_reference_as_reference_to_param<'a, 'b, T>(x: &'a mut &'b mut T, v: T) {
    let r = reborrow_param(x);
    **r = v;
}

fn nested_reference_as_reference_to_param() {
    let mut x = 0;
    let mut rx = &mut x;
    let r = reborrow_param(&mut rx);
    **r = 3;
    assert!(x == 3);
}

// A block of positions after a type parameter.
fn block_after_type_param<'a, 'b, T>(t: T, x: &'a mut &'b mut i32) -> T {
    let p = identity((t, x));
    **p.1 = 4;
    p.0
}

fn call_block_after_type_param() {
    let mut x = 0;
    let mut rx = &mut x;
    let _ = block_after_type_param(true, &mut rx);
    assert!(x == 4);
}

fn main() {}
