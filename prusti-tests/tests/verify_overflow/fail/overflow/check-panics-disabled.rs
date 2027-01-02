//@ compile-flags: -Pcheck_panics=false

fn add(a: u32, b: u32) -> u32 {
    a + b //~ ERROR: attempt to add with overflow
}

fn main() {}
