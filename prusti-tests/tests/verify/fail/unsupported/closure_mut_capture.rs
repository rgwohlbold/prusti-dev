// A closure that captures by mutable reference is reported both where it is
// built and in its own body.

fn captures_mutably(x: &mut u32) {
    let _f = || *x = 1; //~ERROR: closures that capture by mutable reference are not supported yet
    //~^ERROR: closures that capture by mutable reference are not supported yet
}

fn call_shared<F: Fn() -> bool>(f: F) -> bool {
    f()
}

fn captures_shared(x: &u32) -> bool {
    call_shared(|| *x == 1)
}

struct S<'a>(&'a mut u32);

fn captures_struct_with_mutable_reference(s: S<'_>) -> bool {
    call_shared(move || {
        let _s = &s;
        true
    })
}

fn main() {}
