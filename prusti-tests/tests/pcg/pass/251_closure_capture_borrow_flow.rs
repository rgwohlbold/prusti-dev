//@ known-failure
//! Building a closure moves its captures into it. A capture of `&mut y` keeps
//! `y` borrowed as long as the closure is live, so the borrow must flow into
//! the closure rather than end with the capture's temporary.

fn capture_mut() {
    let mut y = 0;
    let mut c = || y = 1;
    c();
    let z = y;
}

fn main() {}
