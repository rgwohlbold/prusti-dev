//@ known-failure
fn main() {
    let x: u64;
    unsafe {
        std::arch::asm!(
            "mov {}, 42",
            out(reg) x
        );
    }
    println!("Value from assembly: {}", x);
}
