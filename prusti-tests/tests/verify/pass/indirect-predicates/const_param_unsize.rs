// `&mut` unsizing of an array whose length is a const parameter exercises
// const-parameter canonicalization in `MergeSplitEnc`.

fn unsize_local<T, const N: usize>(x: &mut [T; N]) {
    let _s: &mut [T] = x;
}

fn unsize_i32<const N: usize>(x: &mut [i32; N]) -> &mut [i32] {
    x
}

fn main() {}
