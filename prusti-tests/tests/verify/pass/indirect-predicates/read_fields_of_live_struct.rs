// Reading through both reference fields of a struct that is still alive,
// without writing through them, then reading the borrowed places once the
// struct is dead.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

fn read_fields() {
    let mut a = 1;
    let mut b = 2;
    let p = Pair {
        left: &mut a,
        right: &mut b,
    };
    assert!(*p.left == 1 && *p.right == 2);
    assert!(a == 1 && b == 2);
}
