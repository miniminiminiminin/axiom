//! Entry point for the standalone portable `ax` CLI binary.
use std::{env, process};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(err) = ax_cli::run(&args) {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
