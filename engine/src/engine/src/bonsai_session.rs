// SPDX-License-Identifier: AGPL-3.0-only
//! Resident Bonsai 9B adapter for the engine. One worker owns one model.
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Clone, Copy, Debug)]
pub enum Policy {
    Auto,
    Cpu,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Input<'a> {
    Prompt(&'a str),
    Tokens(&'a [i32]),
}

#[derive(Serialize)]
pub struct Request<'a> {
    #[serde(flatten)]
    pub input: Input<'a>,
    pub max_tokens: usize,
    /// Override automatic selection for this request only.
    pub cpu: bool,
    /// Include a digest over the raw FP32 vectors for a reference check.
    pub audit: bool,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Decode {
    Auto,
    Cpu,
    Mali,
    Paired,
    Joint,
}

#[derive(Debug, Deserialize)]
pub struct Response {
    pub text: String,
    pub tokens: Vec<i32>,
    pub prompt_tokens: usize,
    pub path: String,
    /// FFN gate/up, down, QKV/Q, attention gate, SSM output.
    pub mali_calls: [usize; 5],
    pub mali_disabled: bool,
    pub decode_calls: [usize; 5],
    pub decode_pairs: usize,
    pub decode_submissions: usize,
    pub decode_path: String,
    pub logits_sha256: Option<String>,
}

pub struct Session {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Session {
    /// Start the installed engine target. Loading errors surface on the first request.
    pub fn open(program: &Path, model: &Path, policy: Policy) -> io::Result<Self> {
        let mut child = Command::new(program)
            .arg(model)
            .arg(match policy {
                Policy::Auto => "auto",
                Policy::Cpu => "cpu",
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        Ok(Self {
            input: child.stdin.take(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        })
    }

    /// Requests start with empty recurrent state and reuse the resident weights.
    pub fn generate(&mut self, request: &Request<'_>) -> io::Result<Response> {
        self.generate_with_decode(request, Decode::Auto)
    }

    /// The session and request CPU overrides also apply to decode.
    pub fn generate_with_decode(
        &mut self,
        request: &Request<'_>,
        decode: Decode,
    ) -> io::Result<Response> {
        let mut value = serde_json::to_value(request)?;
        value["decode"] = serde_json::to_value(decode)?;
        let mut line = serde_json::to_vec(&value)?;
        line.push(b'\n');
        let input = self.input.as_mut().unwrap();
        input.write_all(&line)?;
        input.flush()?;
        let mut reply = String::new();
        if self.output.read_line(&mut reply)? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Bonsai worker exited"));
        }
        let value: serde_json::Value = serde_json::from_str(&reply)?;
        if let Some(message) = value.get("error").and_then(|v| v.as_str()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, message.to_owned()));
        }
        Ok(serde_json::from_value(value)?)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        drop(self.input.take());
        let _ = self.child.wait();
    }
}
