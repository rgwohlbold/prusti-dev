//@ known-failure
fn f(x: &mut &i32) {
    // Reading through `*x` must neither add future edges for `x` nor label
    // the lifetime projections of `x`.
    // Once the borrow held by `_r` is dead, `_r` retains only W.
    loop {
        let _r = *x;
    }
}

struct S<'a> {
    f: &'a u32,
    g: &'a u32,
}

fn repeated_reads(r: &S<'_>) -> u32 {
    // Collapsing `*r` into `r` between the reads also packs the expansion of
    // `*r↓'a`, so the second read expands it afresh and no labelled snapshot
    // of `*r` from the first read stays behind.
    let a = *r.f;
    let b = *r.f;
    let c = *r.g;
    a + b + c
}

fn main() {}
