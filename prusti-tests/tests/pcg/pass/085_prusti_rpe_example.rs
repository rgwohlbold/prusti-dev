fn f<T>(pair: (T, T)) {
    // PCG (forbidden): bb0[3] pre_operands: Expand(_1, _1.0, E)
    let fst = pair.0;
}

fn main(){

}
