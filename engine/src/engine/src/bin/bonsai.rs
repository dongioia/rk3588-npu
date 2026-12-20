// SPDX-License-Identifier: AGPL-3.0-only
#[path = "../bonsai.rs"]
mod bonsai;

fn main() -> std::io::Result<()> {
    bonsai::run(std::env::args_os().skip(1))
}
