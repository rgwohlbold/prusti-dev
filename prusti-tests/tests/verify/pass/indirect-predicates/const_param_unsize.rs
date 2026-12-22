//@ known-failure
// `&mut` unsizing of an array whose length is a const parameter hits
// `UnsupportedConstParam` in `MergeSplitEnc` because
// `RustTyDecomposition::canonical` does not support const parameters yet.

fn unsize<T, const N: usize>(x: &mut [T; N]) -> &mut [T] {
    x
}

fn main() {}
