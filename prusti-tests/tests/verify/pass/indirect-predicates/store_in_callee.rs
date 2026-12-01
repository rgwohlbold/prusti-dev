// An argument is stored in another argument by a callee.

fn store<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut i32) {
    *x = y;
}

fn pass_on<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut i32) {
    store(x, y);
}

fn main() {}
