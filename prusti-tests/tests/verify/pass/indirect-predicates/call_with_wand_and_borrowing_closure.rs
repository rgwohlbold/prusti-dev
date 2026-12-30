//@ known-failure
// Closures that capture by mutable reference are not supported yet: a closure
// has no lifetime positions for its captures. Also, `call` cannot give
// back its by-value closure keyed by the value before the call.
// A call whose result borrows from one argument and that also takes a closure
// by value which mutably borrows `eq`: only the result's wand gives a borrow
// back; the closure's comes back through the postcondition.
fn f<'a, F: FnMut(&i32) -> bool>(x: &'a mut i32, mut c: F) -> &'a mut i32 {
    c(x);
    x
}

fn use_f(v: &mut i32, mut eq: impl FnMut(&i32) -> bool) -> &mut i32 {
    f(v, |y| eq(y))
}

fn main() {}
