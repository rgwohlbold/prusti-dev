// Swapping the two reference fields of a struct, then writing through one of
// them: the write reaches the place the other field borrowed.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

fn swap_fields() {
    let mut a = 1;
    let mut b = 2;
    let mut p = Pair {
        left: &mut a,
        right: &mut b,
    };
    let t = p.left;
    p.left = p.right;
    p.right = t;
    *p.left = 20;
    assert!(b == 20);
}

fn main() {}
