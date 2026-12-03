fn basic<'l, 's>(num: &'l mut i32) -> &'s mut i32
where
    'l: 's,
{
    &mut *num
}

fn basic_user() {
    let mut x = 42;
    let y = basic(&mut x);
    *y = 72;
    drop(x);
}

fn main() {}
