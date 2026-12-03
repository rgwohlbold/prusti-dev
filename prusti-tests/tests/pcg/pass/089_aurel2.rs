fn main() {
    let mut x = 1;
    let y = &mut x;
    *y = 2;
    let mut z = 2;
    let mut rz = &mut z;
    assert!(x == 2);
}
