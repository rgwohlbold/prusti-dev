struct StringList { hd: String, tl: Option<Box<StringList>> }
fn take_head(list: StringList) -> String {
    list.hd
}

fn main() {
}
