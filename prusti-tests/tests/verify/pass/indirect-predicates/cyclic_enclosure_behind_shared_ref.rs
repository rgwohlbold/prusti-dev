// The lifetimes of `Cyclic` enclose each other, which the indirect predicates
// do not support, but a read behind a shared reference does not need them.

struct Cyclic<'a, 'b>(&'a mut &'b mut i32, &'b mut &'a mut i32);

struct S<'a, 'b> {
    cyclic: Cyclic<'a, 'b>,
    n: i32,
}

fn read<'a, 'b>(s: &S<'a, 'b>) -> i32 {
    s.n
}

fn main() {}
