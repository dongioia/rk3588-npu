// SPDX-License-Identifier: AGPL-3.0-only
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=INKLING_GGML");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-changed=graph.cpp");
    let root = PathBuf::from(
        env::var_os("INKLING_GGML").expect("set INKLING_GGML to the pinned llama.cpp checkout"),
    )
    .canonicalize()
    .unwrap();
    let include = root.join("ggml/include");
    let libs = root
        .join("build/bin")
        .canonicalize()
        .expect("build GGML first");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", include.display());
    if env::var_os("CARGO_FEATURE_PLACEMENT").is_some() {
        for file in ["schedule.comp", "schedule.inc", "integer_queue.inc"] {
            println!("cargo:rerun-if-changed={file}");
        }
        let status = Command::new("glslangValidator")
            .args(["-V", "schedule.comp", "--vn", "triad_spv", "-o"])
            .arg(out.join("triad_spv.h"))
            .status().expect("glslangValidator required for placement");
        assert!(status.success());
    }
    let object = out.join("inkling.o");
    let mut compiler = Command::new(env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if env::var_os("CARGO_FEATURE_PLACEMENT").is_some() {
        compiler.args(["-DINKLING_PLACE", "-Wno-missing-field-initializers", "-I"]).arg(&out);
    }
    if env::var_os("CARGO_FEATURE_ADAPTIVE").is_some() {
        assert_eq!(env::var("CARGO_CFG_TARGET_ARCH").unwrap(), "aarch64");
        println!("cargo:rerun-if-changed=adaptive.inc");
        println!("cargo:rerun-if-changed=down.inc");
        if env::var_os("CARGO_FEATURE_TOKEN").is_some() {
            println!("cargo:rerun-if-changed=token.inc");
            compiler.arg("-DINKLING_TOKEN");
        }
        let private = root.join("ggml/src");
        println!(
            "cargo:rerun-if-changed={}",
            private.join("ggml-common.h").display()
        );
        compiler
            .args(["-DINKLING_ADAPTIVE", "-mcpu=cortex-a76", "-I"])
            .arg(private);
    }
    assert!(
        compiler
            .args(["-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra", "-I"])
            .arg(include)
            .args(["-c", "graph.cpp", "-o"])
            .arg(&object)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("crs")
            .arg(out.join("libinkling.a"))
            .arg(object)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", libs.display());
    println!("cargo:rustc-link-lib=static=inkling");
    if env::var_os("CARGO_FEATURE_PLACEMENT").is_some() {
        println!("cargo:rustc-link-lib=dylib=vulkan");
    }
    for name in ["ggml", "ggml-cpu", "ggml-base", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={name}");
    }
}
