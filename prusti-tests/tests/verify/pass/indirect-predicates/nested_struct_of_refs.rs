// Writing through a reference in a struct that is itself a field of a struct,
// then reading the borrowed places once the outer struct is dead.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

struct Outer<'a> {
    inner: Pair<'a>,
    n: i32,
}

fn write_through_inner() {
    let mut a = 1;
    let mut b = 2;
    let o = Outer {
        inner: Pair {
            left: &mut a,
            right: &mut b,
        },
        n: 0,
    };
    *o.inner.left = 10;
    *o.inner.right = 20;
    assert!(a == 10 && b == 20);
}

fn main() {}
