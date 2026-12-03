struct List {
    head: i32,
    tail: Option<Box<List>>,
}

fn foo<'a: 'a>(list: &'a mut List) {
    let mut l = &mut list.tail;
}

fn main() {
}
