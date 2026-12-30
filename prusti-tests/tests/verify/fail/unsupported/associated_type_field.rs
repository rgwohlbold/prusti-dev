// The fields of a struct or enum can only be used if none of them has a type
// containing an associated type that can hold references.

trait Assoc {
    type Out;
}

struct S<T: Assoc> {
    out: <T as Assoc>::Out,
    n: i32,
}

fn move_field<T: Assoc>(s: S<T>) -> <T as Assoc>::Out {
    s.out //~ERROR: using the fields of `S<T>` is not supported yet
}

fn write_other_field<T: Assoc>(s: &mut S<T>) {
    s.n = 1; //~ERROR: using the fields of `S<T>` is not supported yet
}

enum E<T: Assoc> {
    Some(Option<<T as Assoc>::Out>),
    None,
}

fn match_enum<T: Assoc>(e: E<T>) -> Option<<T as Assoc>::Out> {
    match e {
        E::Some(out) => out, //~ERROR: using the fields of `E<T>` is not supported yet
        E::None => None,
    }
}

struct Mutable<'a>(&'a mut i32);

impl<'a> Assoc for Mutable<'a> {
    type Out = &'a mut i32;
}

fn build_with_reference<'a>(out: &'a mut i32) -> S<Mutable<'a>> {
    S { out, n: 0 } //~ERROR: is not supported yet
}

// The associated type is behind a shared reference.
fn borrow_shared<T: Assoc>(s: &S<T>) -> &<T as Assoc>::Out {
    &s.out
}

struct Int;

impl Assoc for Int {
    type Out = i32;
}

// The associated type is known not to hold references.
fn increment(s: &mut S<Int>) -> i32 {
    s.n += 1;
    s.out
}

fn main() {}
