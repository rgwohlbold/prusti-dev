struct S<'a> {
    x: &'a mut i32,
}

fn g<'a, 'b>(s: &'a mut S<'b>) {}

fn f<'a, 'b>(s: &'a mut S<'b>) {
    // The lifetime projection should be labelled at this point
    g(s);
}

fn main() {}
