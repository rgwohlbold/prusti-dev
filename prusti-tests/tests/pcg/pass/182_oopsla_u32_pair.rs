struct U32Pair<'a>(&'a mut u32, &'a mut u32);

fn main() {
    let mut x = 0;
    let mut y = 1;
    let mut rx = &mut x;
    let mut ry = &mut y;
    let pair = U32Pair(rx, ry);
}
