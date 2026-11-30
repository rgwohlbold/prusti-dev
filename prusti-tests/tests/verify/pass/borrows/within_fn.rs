fn ints() {
    let x = 42;
    let y = &x;
    assert!(*y == 42);
    assert!(x == 42);
}

fn bools() {
    let x = true;
    let y = &x;
    assert!(*y == true);
    assert!(x == true);
}

fn foo(_v: &mut [&mut i32]) {}

fn consume() {
    let mut x = 4_i32;
    let mut y = [&mut x];
    foo(&mut y);
}

struct Inner<'a> {
    r: &'a i32,
}

struct Outer<'a, 'b> {
    i: &'b Inner<'a>,
}

// Reading through the shared reference in `o.i` keeps a view of the
// reference's lifetime projection, while the reference's snapshot holds its
// full value.
fn shared_ref_in_struct() {
    let a = 5;
    let i = Inner { r: &a };
    let o = Outer { i: &i };
    let v = *o.i.r + 1;
    assert!(v == 6);
}
