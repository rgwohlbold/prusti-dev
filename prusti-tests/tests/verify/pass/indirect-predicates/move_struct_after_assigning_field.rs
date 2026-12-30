// Assigning a borrow to a reference field of a struct, moving the struct, then
// writing through the field: the write reaches the newly borrowed place, not
// the one that the field borrowed before.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

fn assign_and_move() {
    let mut a = 1;
    let mut b = 2;
    let mut c = 3;
    let mut p = Pair {
        left: &mut a,
        right: &mut b,
    };
    p.left = &mut c;
    let q = p;
    *q.left = 30;
    assert!(a == 1 && b == 2 && c == 30);
}
