//@ known-failure
struct W<T> {
    f: T,
}

fn loop1(w: W<&mut i32>, n: u32) {
    let mut i = 0;
    // The loop head expands `w`. The entry edge reports the expansion of its
    // lifetime projection and the label of the expanded projection; the back
    // edge, where the expansion already exists, does not report it again.
    while i < n {
        *w.f = 1;
        i += 1;
    }
}

fn main() {}
