// Edges between `RegionsIn` projections when a value is moved, borrowed or
// assigned. An edge exists only between projections of the same type parameter
// or the same alias type.

trait AssocWithLifetime<'a> {
    type Out;
}

trait AssocWithTwoLifetimes<'a, 'b> {
    type Out;
}

trait AssocWithoutLifetime {
    type Out;
}

fn params<T, U>(x: (T, U)) -> (T, U) {
    let y = x;
    y
}

fn borrow_pair<T, U>(mut x: (T, U)) -> (T, U) {
    let r = &mut x;
    let _ = r;
    x
}

fn assign_pair<T, U>(x: &mut (T, U), y: (T, U)) {
    *x = y;
}

fn alias_and_param<T: AssocWithoutLifetime>(x: (T, <T as AssocWithoutLifetime>::Out)) -> (T, <T as AssocWithoutLifetime>::Out) {
    let y = x;
    y
}

fn different_aliases<I: Iterator, J: Iterator>(x: (I::Item, J::Item)) -> (I::Item, J::Item) {
    let y = x;
    y
}

// Both aliases mention `'a`, but they are still different types.
fn aliases_sharing_a_lifetime<'a, T: AssocWithLifetime<'a> + AssocWithTwoLifetimes<'a, 'a>>(
    x: (<T as AssocWithLifetime<'a>>::Out, <T as AssocWithTwoLifetimes<'a, 'a>>::Out),
) -> (<T as AssocWithLifetime<'a>>::Out, <T as AssocWithTwoLifetimes<'a, 'a>>::Out) {
    let y = x;
    y
}

// The regions in the alias are renumbered differently for `x` and `y`.
fn same_alias<'a, T: AssocWithLifetime<'a>>(x: <T as AssocWithLifetime<'a>>::Out) -> <T as AssocWithLifetime<'a>>::Out {
    let y = x;
    y
}

struct W<'a, T: AssocWithTwoLifetimes<'a, 'a>> {
    f: <T as AssocWithTwoLifetimes<'a, 'a>>::Out,
}

// The type of `w.f` contains the same region twice.
fn same_alias_repeated_region<'a, T: AssocWithTwoLifetimes<'a, 'a>>(w: W<'a, T>) -> <T as AssocWithTwoLifetimes<'a, 'a>>::Out {
    let y = w.f;
    y
}

fn main() {}
