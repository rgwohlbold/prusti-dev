//@ known-failure
fn f<'a, 'b, 'c>(
    // 'c : 'b : 'a
    x: &'a mut &'b mut &'c mut i32,
    y: &'b mut &'c mut i32,
    z: &'c mut i32,
) {
    // std::mem::swap(**x, *y);
    *y = z;
    *x = y;

}

// fn caller() {
//     let mut a = 1;
//     let mut b = 2;
//     let mut c = 3;
//     let mut ra = &mut a;
//     let mut rb = &mut b;
//     let mut rc = &mut c;
//     let mut rra = &mut ra;
//     let mut rrb = &mut rb;
//     let mut rrra = &mut rra;

//     f(rrra, rrb, rc);

//     ***rrra = 1;
//     **rrb = 1;
//     *rc = 4;
// }

fn main() {
    let mut a = 1;
    let mut b = 2;
    let mut c = 3;
    let mut ra = &mut a; // &'c mut i32
    let mut rb = &mut b; // &'c mut i32
    let mut rc = &mut c; // &'c mut i32
    let mut rra = &mut ra; // &'b mut &'c mut i32
    let mut rrb = &mut rb; // &'b mut &'c mut i32
    let mut rrra = &mut rra; // &'a mut &'b mut &'c mut i32


    // let trrra = &mut *rrra;
    // let trrb = &mut *rrb;
    // let trc = &mut *rc;
    f(rrra, rrb, rc);


    // If the order were changed, the program would not compile
    ***rrra = 1; // 'a dies here
    **rrb = 1; // 'b dies here
    *rc = 4; // 'c dies here

}
