fn user(x: [i32; 3]) {}

fn main() {
    let mut x = [13, 37, 72];
    let y: &mut [i32] = &mut x;
    y[1] = 3;
    user(x);
}
