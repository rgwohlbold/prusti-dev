// Copies of a value of a `Copy` type with a lifetime parameter, each of which
// holds its own indirect predicates: copied out of a shared reference, and
// copied twice from the same place.

#[derive(Clone, Copy)]
struct Q<'a, T> {
    r: &'a T,
    t: T,
}

fn copy_out_of_shared_ref<'a>(x: &Q<'a, u32>) -> Q<'a, u32> {
    *x
}

fn copy_generic_out_of_shared_ref<'a, T: Copy>(x: &Q<'a, T>) -> Q<'a, T> {
    *x
}

fn copy_nested_out_of_shared_ref<'a, 'b>(x: &Q<'a, Q<'b, u32>>) -> Q<'a, Q<'b, u32>> {
    *x
}

fn copy_twice<'a, T: Copy>(x: Q<'a, T>) -> (Q<'a, T>, Q<'a, T>) {
    (x, x)
}

fn read_copies() {
    let a = 1;
    let q = Q { r: &a, t: 2 };
    let p = &q;
    let c = *p;
    let (d, e) = (c, c);
    assert!(*d.r == 1 && e.t == 2);
}

fn main() {}
