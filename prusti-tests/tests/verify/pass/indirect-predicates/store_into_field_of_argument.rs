// An argument is stored in a field behind another argument.

struct Pair<'b> {
    left: &'b mut i32,
    right: &'b mut i32,
}

fn store<'a, 'b>(p: &'a mut Pair<'b>, y: &'b mut i32) {
    p.left = y;
}

fn main() {}
