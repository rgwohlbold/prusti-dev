//@ known-failure
struct List<'a, T> {
    head: &'a mut T,
    tail: Option<Box<List<'a, T>>>,
}

impl<'a, T> List<'a, T> {
    fn push(&mut self, value: &'a mut T) {}
}

fn main() {
    let mut v1 = 1;
    let mut v2 = 2;
    let mut v3 = 3;
    let mut rv1 = &mut v1;
    let mut rv2 = &mut v2;
    let mut rv3 = &mut v3;
    let mut list: List<'_, i32> = List {
        head: rv1,
        tail: None,
    };
    list.push(rv2);
    // list|'a should not be a placeholder here
    let y = 1;
    list.push(rv3);
}
