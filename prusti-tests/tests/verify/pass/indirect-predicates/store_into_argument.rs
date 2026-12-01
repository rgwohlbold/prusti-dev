// An argument is stored behind a reference in another argument.

fn store<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut i32) {
    *x = y;
}

fn store_conditionally<'a, 'b>(c: bool, x: &'a mut &'b mut i32, y: &'b mut i32) {
    if c {
        *x = y;
    }
}

fn store_through_local<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut i32) {
    let t = y;
    *x = t;
}

fn store_reborrow_of_field<'a, 'b>(x: &'a mut &'b mut i32, y: &'b mut (i32, i32)) {
    *x = &mut y.0;
}

fn store_in_enum<'a, 'b>(x: &'a mut Option<&'b mut i32>, y: &'b mut i32) {
    *x = Some(y);
}

fn main() {}
