fn f(x: Result<Option<usize>, ()>) {
    if let Ok(s @ Some(y)) = x {
        let r = &s;
        let d = *r;
    }
}

fn main() {}
