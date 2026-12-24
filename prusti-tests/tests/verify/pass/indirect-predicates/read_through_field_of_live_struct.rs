// Reading through a reference field of a struct while the struct is still
// alive. Writing through the field, and reading the borrowed place once the
// struct is dead, both verify.

struct Pair<'a> {
    left: &'a mut i32,
    right: &'a mut i32,
}

fn read_back() {
    let mut a = 5;
    let mut b = 6;
    let p = Pair {
        left: &mut a,
        right: &mut b,
    };
    *p.left = 50;
    assert!(*p.left == 50);
}

fn main() {}
