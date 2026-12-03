//@ known-failure
struct Pair {
    first: i32,
    second: i32,
}

fn mixed_fields(mut pair: Pair, run: bool) -> i32 {
    while run {
        pair.first = pair.second;
        std::hint::black_box(&pair.second);
    }
    pair.first
}

fn read_aggregate(pair: Pair, run: bool) -> Pair {
    while run {
        std::hint::black_box(&pair);
        std::hint::black_box(pair.first);
    }
    pair
}

fn read_borrowed_field(pair: &mut Pair, run: bool) {
    while run {
        std::hint::black_box(&pair.first);
    }
    pair.first = 3;
}

fn nested(mut value: i32, outer: bool, inner: bool) -> i32 {
    while outer {
        value += 1;
        while inner {
            std::hint::black_box(&value);
        }
        value += 1;
    }
    value
}

fn main() {}
