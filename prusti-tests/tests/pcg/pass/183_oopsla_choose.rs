//@ known-failure
fn choose<'a, T>(c: bool, x: &'a mut T, y: &'a mut T) -> &'a mut T {
    if c {
        x
    } else {
        y
    }
}

fn f<'a>(ra: &'a mut u32, rb: &'a mut u32) {
    let res = choose(true, ra, rb);
    *res = 10;
}

fn main() {}
