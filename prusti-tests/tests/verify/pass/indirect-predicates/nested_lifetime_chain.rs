// A chain of nodes, each holding a reborrow of the next one through a
// lifetime that also appears in the referent's type, so the predicate of a
// node's lifetime holds those of all the nodes behind it.

use prusti_contracts::*;

struct Node<'a> {
    val: i32,
    next: Option<&'a mut Node<'a>>,
}

fn read_head() {
    let mut n3 = Node { val: 3, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n3) };
    let n1 = Node { val: 1, next: Some(&mut n2) };
    assert!(n1.val == 1);
}

fn read_through_head() {
    let mut n3 = Node { val: 3, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n3) };
    let n1 = Node { val: 1, next: Some(&mut n2) };
    if let Some(r) = n1.next {
        assert!(r.val == 2);
    }
}

fn longer_chain() {
    let mut n1 = Node { val: 1, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n1) };
    let mut n3 = Node { val: 3, next: Some(&mut n2) };
    let mut n4 = Node { val: 4, next: Some(&mut n3) };
    let mut n5 = Node { val: 5, next: Some(&mut n4) };
    let n6 = Node { val: 6, next: Some(&mut n5) };
    assert!(n6.val == 6);
}

struct M<'b> {
    r: &'b mut i32,
}

struct W<'a> {
    m: &'a mut M<'a>,
}

fn write_through_nested() {
    let mut x = 1;
    let mut m = M { r: &mut x };
    let w = W { m: &mut m };
    *w.m.r = 5;
    assert!(x == 5);
}

fn main() {}
