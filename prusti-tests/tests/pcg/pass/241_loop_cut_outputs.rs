//@ known-failure
struct List<'a, 'b> {
    first: &'a mut i32,
    second: &'b mut i32,
    tail: Option<Box<List<'a, 'b>>>,
}

fn consume(mut list: List<'_, '_>) {
    // Cutting the paths through tail must preserve both sibling fields.
    // Each field remains connected only to its original remote projection.
    while let Some(tail) = list.tail {
        list = *tail;
    }
}

fn main() {}
