//@ known-failure
// Closures that capture by mutable reference are not supported yet: a closure
// has no lifetime positions for its captures. Also, `call` cannot give
// back its by-value closure keyed by the value before the call.
// A call without wands that takes a closure by value which mutably borrows
// `eq`: the postcondition gives the borrow back.
fn call<F: FnMut(&i32) -> bool>(mut c: F) -> bool {
    c(&1)
}

fn use_call(mut eq: impl FnMut(&i32) -> bool) -> bool {
    call(|y| eq(y))
}

fn main() {}
