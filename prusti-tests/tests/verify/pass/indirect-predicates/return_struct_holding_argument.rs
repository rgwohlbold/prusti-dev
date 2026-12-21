// The result holds an argument's reference, directly or inside an enum: the
// wand that gives the argument back takes the reference out of the result.

struct Leaf {
    val: i32,
}

struct Link<'a> {
    val: i32,
    next: &'a mut Leaf,
}

struct Holder<'a> {
    val: i32,
    next: Option<&'a mut Leaf>,
}

fn link<'a>(v: i32, tail: &'a mut Leaf) -> Link<'a> {
    Link { val: v, next: tail }
}

fn hold<'a>(v: i32, tail: &'a mut Leaf) -> Holder<'a> {
    Holder {
        val: v,
        next: Some(tail),
    }
}

fn main() {}
