//! Binary entrypoint for `qhs`.

use std::process::ExitCode;

use qhs_cli::cli::{execute, parse_args};

fn main() -> ExitCode {
    let args = std::env::args().skip(1);
    match parse_args(args).and_then(execute) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code as u8),
        Err(err) => {
            eprintln!("error [{}]: {err}", err.error_code());
            ExitCode::from(err.exit_code() as u8)
        }
    }
}
