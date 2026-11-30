struct Point {
    x: u32,
    y: u32,
}

fn read_fields_then_overwrite(p: &mut Point) {
    let _x = p.x;
    let _y = p.y;
    // Under the eager strategy the expansion of `*p` is packed up as soon as
    // both fields hold the same capability, i.e. here. Under the lazy strategy
    // it survives until a capability to `*p` is required.

    // Overwriting `*p` requires a capability that `*p` cannot hold while it is
    // expanded, so the expansion is packed just in time.
    *p = Point { x: 1, y: 2 };
}

fn main() {}
