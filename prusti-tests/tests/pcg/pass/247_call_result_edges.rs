//@ known-failure
// Edges from the arguments of a call into its result. Only regions that may
// flow into the result according to both the callee's signature and the
// borrow checker get an edge.

// The result of `take` cannot hold the local `&mut v` borrow, so it does not
// block `v`, which must be available again for the implicit `drop(v)`.
fn take<T>(v: &mut Vec<T>) -> T {
    unimplemented!()
}

// The caller chooses `T`, so a value of type `T` cannot hold a borrow created
// in the body.
fn generic<T>(mut v: Vec<T>) -> T {
    take(&mut v)
}

// The result has type `&'static i32`, so it cannot hold the borrow even though
// `take` returns its type parameter `T`.
fn static_ref(mut v: Vec<&'static i32>) -> &'static i32 {
    take(&mut v)
}

fn id<T>(x: T) -> T {
    x
}

// Both references map to `RegionsIn(T)` in the signature of `id`, but the
// borrows under `'a` and `'b` do not flow into each other.
fn id_pair<'a, 'b>(x: (&'a mut i32, &'b mut i32)) -> (&'a mut i32, &'b mut i32) {
    id(x)
}

fn first<'a, 'b>(x: &'a u32, _y: std::cell::Cell<&'b u32>) -> &'a u32 {
    x
}

// `first`'s signature does not let `'b` flow into `'a`. The borrow checker
// alone would allow it, since `Cell` forces both to `'c` at this call.
fn first_with_cell<'c>(x: &'c u32, y: std::cell::Cell<&'c u32>) -> &'c u32 {
    first(x, y)
}

fn main() {}
