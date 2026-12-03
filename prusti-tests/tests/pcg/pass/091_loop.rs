//@ known-failure
struct List {
    head: u32,
    tail: Option<Box<List>>,
}

impl List {
    fn get_nth_loop(&mut self, n: usize) -> &mut u32 {
        let mut x = 0;
        let y = &mut x;
        let z = &mut *y;
        let mut i = 0;
        let mut current = self;
        while i < n {
            current = match current.tail {
                Some(ref mut tail) => tail,
                None => unreachable!(),
            };
            i += 1;
        }
        let a = *z;
        &mut current.head
    }
}

fn main() {}
