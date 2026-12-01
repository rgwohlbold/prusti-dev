// Destructuring an array of mutable references with a slice pattern and
// writing through its elements.

fn destructure() {
    let mut x = 1;
    let mut y = 2;
    let arr = [&mut x, &mut y];
    let [p, q] = arr;
    *p = 3;
    *q = 4;
    assert!(x == 3 && y == 4);
}

fn main() {}
