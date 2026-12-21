// A generic struct holding a reference is moved into a function that returns
// the reference.

struct Cell<'a, T> {
    r: &'a mut T,
}

fn unwrap_cell<'a, T>(c: Cell<'a, T>) -> &'a mut T {
    c.r
}

fn main() {}
