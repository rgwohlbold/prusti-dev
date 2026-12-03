fn main() {
    let mut x = 0;
    let mut y = &mut x;
    *y = 5;
}
