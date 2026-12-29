// The two borrows in a call's result end at different points: the end of each
// one applies the wand that gives back its argument, and leaves the other
// borrow's wand for later.

extern crate prusti_contracts;
use prusti_contracts::*;

#[ensures(*result.0 == old(*x) && *result.1 == old(*y))]
fn pair<'a, 'b>(x: &'a mut i32, y: &'b mut i32) -> (&'a mut i32, &'b mut i32) {
    (x, y)
}

#[ensures(*result == old(*p.0))]
fn first<'a, 'b>(p: (&'a mut i32, &'b mut i32)) -> &'a mut i32 {
    p.0
}

#[ensures(*result == old(*p.1))]
fn second<'a, 'b>(p: (&'a mut i32, &'b mut i32)) -> &'b mut i32 {
    p.1
}

fn second_ends_first() {
    let mut x = 1;
    let mut y = 2;
    let a = first(pair(&mut x, &mut y));
    y = 5;
    prusti_assert!(*a == 1);
    *a = 6;
    prusti_assert!(y == 5);
}

fn first_ends_first() {
    let mut x = 1;
    let mut y = 2;
    let b = second(pair(&mut x, &mut y));
    x = 5;
    prusti_assert!(*b == 2);
    *b = 6;
    prusti_assert!(x == 5);
}

fn main() {}
