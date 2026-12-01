// An argument is stored through a local reborrow of another argument.

fn store<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut i32) {
    let r = &mut *x;
    *r = y;
}

fn main() {}
