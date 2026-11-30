//@ known-failure
fn f<'a, 'b>(x: &'a mut Vec<&'b mut i32>, y: &'a mut Vec<&'b mut i32>) {
    let y_ref = y.pop().unwrap();
    // The future of `*y|13` shouldn't be blocked by an RP with a labelled place

    // After `y.pop()`, `y` should be accessible again
    x.push(y_ref);
}

struct Wrap<'a, T> {
    inner: &'a mut T,
}

// Moving the reborrow of `**x` into `w` moves the future edge of its inner
// region `'b` to `w|'b`, not to `w|'a`: the borrow of `**x` then ends when `w`
// dies, and `**x` can be borrowed again.
fn moved_into_struct<'b>(x: &mut &mut &'b u32) {
    let w = Wrap { inner: *x };
    let _ = w;
    let _y = &mut **x;
}

fn main() {
}
