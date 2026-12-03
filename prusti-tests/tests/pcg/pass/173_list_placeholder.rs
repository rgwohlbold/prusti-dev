//@ known-failure
struct List<T> {
    head: T,
    tail: Option<Box<List<T>>>,
}

fn f<'a>(mut list: List<&'a mut i32>, s: &'a mut i32) -> List<&'a mut i32> {
    let h1 = list.head;
    list.head = s;
    // `list` is owned, we shouldn't have future projections

    // After list is re-packed, its memory comes from _4 after bb0[4]↓'?10
    // (reborrow of s for list.head) and the old version of list for list.tail



    list
}

fn main(){}
