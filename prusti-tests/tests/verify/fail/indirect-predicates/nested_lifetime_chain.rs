// The chains of `verify/pass/indirect-predicates/nested_lifetime_chain.rs`
// with wrong assertions.

use prusti_contracts::*;

struct Node<'a> {
    val: i32,
    next: Option<&'a mut Node<'a>>,
}

fn end_of_chain() {
    let mut n3 = Node { val: 3, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n3) };
    let n1 = Node { val: 1, next: Some(&mut n2) };
    prusti_assert!(false); //~ ERROR: the asserted expression might not hold
}

fn read_through_head() {
    let mut n3 = Node { val: 3, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n3) };
    let n1 = Node { val: 1, next: Some(&mut n2) };
    if let Some(r) = n1.next {
        prusti_assert!(r.val == 3); //~ ERROR: the asserted expression might not hold
    }
}

fn main() {}
