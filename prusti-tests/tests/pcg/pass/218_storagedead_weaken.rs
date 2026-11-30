//@ compile-flags: --crate-type=lib
fn bar() -> *mut i32 {
    let mut x = 5;
    &raw mut x
    // Before the storagedead, there should be a weaken from E to W
}
