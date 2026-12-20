//! `cargo run -p iris-env > clanker/env.md`: the table of every variable.

fn main() {
    print!("{}", iris_env::markdown());
}
