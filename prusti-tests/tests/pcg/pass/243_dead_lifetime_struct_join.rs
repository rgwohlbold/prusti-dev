//@ known-failure
// A struct whose lifetime is dead on one branch must still join with a branch
// that reads through it.
struct Ctx {
    r: i32,
}

impl Ctx {
    fn row(&self) -> &i32 {
        &self.r
    }
}

struct T<'a> {
    ctx: &'a mut Ctx,
    valid: bool,
}

fn arg<'a>(t: T<'a>) -> Option<&'a i32> {
    if t.valid { Some(t.ctx.row()) } else { None }
}

fn local<'a>(t: T<'a>) -> Option<&'a i32> {
    // `u` is W on the `else` branch and read-expanded on the other, so the
    // join leaves it without capability until its StorageDead.
    let u = t;
    if u.valid { Some(u.ctx.row()) } else { None }
}

struct W<'a> {
    f: &'a mut i32,
}

fn written(w: W<'_>, c: bool) {
    // Removing the expansion of `w`'s lifetime projection hands the loans of
    // `w.f` back, so `w.f` is weakened instead of being packed back into `w`.
    if c {
        *w.f = 1;
    }
}

fn main() {}
