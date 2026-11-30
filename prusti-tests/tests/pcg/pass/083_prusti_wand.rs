struct T {
    val: i32
}

fn identity_use2() {
    let mut t = T { val: 5 };
    assert!(t.val == 5);

    let y = &mut t;
}

fn main() {}
