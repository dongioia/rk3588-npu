// SPDX-License-Identifier: AGPL-3.0-only
//! Run before Tokio and OpenMP start. Keep the Bonsai GGML backend local to this process.
use std::{env, ffi::OsString, io, os::unix::process::CommandExt, process::Command};

pub fn run(args: impl Iterator<Item = OsString>) -> io::Result<()> {
    let args: Vec<_> = args.collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("bonsai MODEL.gguf [auto|cpu]\nRead one JSON request per line on stdin.");
        return Ok(());
    }
    let policy = args.get(1).map(|v| v.as_os_str()).unwrap_or("auto".as_ref());
    if !(1..=2).contains(&args.len()) || (policy != "cpu" && policy != "auto") {
        return Err(io::Error::other("expected MODEL.gguf [auto|cpu]"));
    }
    // libgomp can pin its master to one core before the worker enters main.
    let status = std::fs::read_to_string("/proc/thread-self/status")?;
    if !status.lines().any(|line| {
        line.strip_prefix("Cpus_allowed_list:").is_some_and(|s| s.trim() == "4-7")
    }) {
        return Err(io::Error::other("run with taskset -c 4-7"));
    }
    let dir = env::current_exe()?.with_file_name("bonsai-runtime");
    let worker = dir.join("worker");
    if !worker.is_file() {
        return Err(io::Error::other("missing Bonsai runtime, build TARGET=bonsai"));
    }
    Err(Command::new(worker)
        .arg(&args[0])
        .arg(policy)
        .arg(dir.join("mali.so"))
        .env("LD_LIBRARY_PATH", &dir)
        .env("OMP_NUM_THREADS", "4")
        .env("OMP_PLACES", "{4},{5},{6},{7}")
        .env("OMP_PROC_BIND", "close")
        .env("OMP_MAX_ACTIVE_LEVELS", "1")
        .env("OMP_THREAD_LIMIT", "4")
        .env("OMP_WAIT_POLICY", "PASSIVE")
        .env("MESA_SHADER_CACHE_DISABLE", "true")
        .exec())
}
