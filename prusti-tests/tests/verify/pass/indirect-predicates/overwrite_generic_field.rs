// Overwriting a field of a type parameter's type through a mutable reference:
// the postcondition lacks the predicate of the value it replaced.

struct Two<T> {
    first: T,
    second: T,
}

fn replace_first<T>(t: &mut Two<T>, v: T) {
    t.first = v;
}

fn main() {}
