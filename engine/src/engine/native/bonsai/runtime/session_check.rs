// SPDX-License-Identifier: AGPL-3.0-only
// Compile with the same serde dependencies as the engine for a board smoke test.
#[path = "../../../src/bonsai_session.rs"]
mod bonsai;
use bonsai::{Decode, Input, Policy, Request, Session};
use std::io::{self, Read};
use std::path::Path;

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let mut session = Session::open(Path::new(&args[1]), Path::new(&args[2]), Policy::Auto)?;
    let mut oracle = std::fs::File::open(&args[3])?;
    let mut tokens = [0; 64];
    for t in &mut tokens {
        let mut bytes = [0; 4];
        oracle.read_exact(&mut bytes)?;
        *t = i32::from_le_bytes(bytes);
    }
    let mut expected = [0; 4];
    oracle.read_exact(&mut expected)?;
    let mut req = Request {
        input: Input::Tokens(&tokens),
        max_tokens: 2,
        cpu: false,
        audit: true,
    };
    let result = session.generate_with_decode(&req, Decode::Paired)?;
    assert_eq!(result.decode_path, "mali");
    assert_eq!(result.decode_calls, [64, 32, 32, 24, 24]);
    assert_eq!(result.decode_pairs, 32);
    assert_eq!(result.decode_submissions, 144);
    assert_eq!(result.path, "B");
    assert_eq!(result.mali_calls, [62, 31, 32, 24, 24]);
    assert_eq!(result.tokens[0], i32::from_le_bytes(expected));
    req.cpu = true;
    let cpu = session.generate_with_decode(&req, Decode::Paired)?;
    assert_eq!(cpu.decode_path, "cpu");
    assert_eq!(cpu.decode_calls, [0; 5]);
    assert_eq!(cpu.decode_pairs, 0);
    assert_eq!(cpu.decode_submissions, 0);
    assert_eq!(cpu.path, "cpu");
    assert_eq!(cpu.mali_calls, [0; 5]);
    assert_eq!(cpu.tokens, result.tokens);
    assert_eq!(cpu.logits_sha256.as_deref().unwrap().len(), 64);
    assert_eq!(cpu.logits_sha256, result.logits_sha256);
    req.cpu = false;
    req.input = Input::Prompt("Hello");
    let text = session.generate(&req)?;
    assert_eq!(text.prompt_tokens, 1);
    assert_eq!(text.decode_path, "cpu");
    assert!(!text.mali_disabled);
    println!("session B cpu text ok");
    Ok(())
}
