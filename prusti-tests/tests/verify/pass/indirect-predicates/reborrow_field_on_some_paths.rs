// A reference field of a struct is reborrowed on some paths only, and another
// field is reborrowed after the paths join.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

fn one_branch(c: bool, p: Pair) {
    let mut z = 0;
    let l: &mut i32 = if c { &mut *p.left } else { &mut z };
    let r: &mut i32 = &mut *p.right;
    *l = 1;
    *r = 2;
}

fn two_branches(c: bool, d: bool, p: Pair) {
    let mut z = 0;
    let mut w = 0;
    let l: &mut i32 = if c { &mut *p.left } else { &mut z };
    let r: &mut i32 = if d { &mut *p.right } else { &mut w };
    *l = 1;
    *r = 2;
}

fn local_struct(c: bool) {
    let mut a = 1;
    let mut b = 2;
    let mut z = 0;
    let p = Pair {
        left: &mut a,
        right: &mut b,
    };
    let l: &mut i32 = if c { &mut *p.left } else { &mut z };
    let r: &mut i32 = &mut *p.right;
    *l = 5;
    *r = 7;
    assert!(b == 7);
    assert!(if c { a == 5 && z == 0 } else { a == 1 && z == 5 });
}
