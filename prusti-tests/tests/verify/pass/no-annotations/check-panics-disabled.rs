//@ compile-flags: -Pcheck_panics=false

fn f(x: u32) {
    assert!(x > 5);
    unimplemented!()
}

fn runtime_checks(a: &[u32], i: usize, x: u32) -> u32 {
    a[i] / x + a[i] % x
}

fn main() {}
