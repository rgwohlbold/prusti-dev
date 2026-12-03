//@ known-failure
fn remote_shared(x: &i32) {
    loop {
        std::hint::black_box(&x);
    }
}

fn remote_mutable(x: &mut i32) {
    loop {
        std::hint::black_box(&x);
    }
}

fn local_root() {
    let mut value = 0;
    let r = &mut value;
    loop {
        std::hint::black_box(&r);
    }
}

fn reassigned_remote(mut x: &i32) {
    loop {
        x = std::hint::black_box(x);
    }
}

fn reassigned_local() {
    let mut value = 0;
    let mut r = &mut value;
    loop {
        r = std::hint::black_box(r);
    }
}

fn mixed_blockers(mut moving: &i32, stable: &i32) {
    loop {
        moving = std::hint::black_box(moving);
        std::hint::black_box(stable);
    }
}

fn main() {}
