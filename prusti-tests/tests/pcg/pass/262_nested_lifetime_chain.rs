// A chain of nodes, each reborrowing the previous one through a lifetime of
// the referent's type; all loans and their edges end at `StorageDead(_10)`.
struct Node<'a> {
    val: i32,
    next: Option<&'a mut Node<'a>>,
}

fn main() {
    let mut n1 = Node { val: 1, next: None };
    let mut n2 = Node { val: 2, next: Some(&mut n1) };
    let n3 = Node { val: 3, next: Some(&mut n2) };
}
