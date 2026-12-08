// Generates the Level Zero bindings with bindgen and links ze_loader.
// Linux: the system headers (libze-dev) and libze_loader.so; clang's resource headers come from gcc.
// Windows: the Level Zero SDK (level-zero-win-sdk: include/ and lib/ze_loader.lib) from Q4_ZE_SDK; the loader DLL
// itself ships with the GPU driver. bindgen needs libclang (LIBCLANG_PATH).
use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=Q4_ZE_SDK");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("ze.rs");
    let mut b = bindgen::Builder::default().header("wrapper.h");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let sdk = PathBuf::from(env::var("Q4_ZE_SDK").expect("Q4_ZE_SDK = the Level Zero Windows SDK folder (include/, lib/)"));
        println!("cargo:rustc-link-search=native={}", sdk.join("lib").display());
        println!("cargo:rustc-link-lib=dylib=ze_loader");
        b = b.clang_arg(format!("-I{}", sdk.join("include").display()));
    } else {
        println!("cargo:rustc-link-lib=dylib=ze_loader");
        // Only libclang is installed, not clang's resource headers: take stddef.h etc. from gcc.
        let gcc_inc = std::process::Command::new("gcc").arg("-print-file-name=include").output().expect("gcc");
        let gcc_inc = String::from_utf8_lossy(&gcc_inc.stdout).trim().to_string();
        b = b.clang_arg(format!("-I{gcc_inc}"));
    }
    b.allowlist_function("ze.*")
        .allowlist_type("_?ze_.*")
        .allowlist_var("ZE_.*")
        .derive_default(true)
        .derive_debug(true)
        .prepend_enum_name(false)
        .layout_tests(false)
        .generate()
        .expect("bindgen over ze_api.h")
        .write_to_file(out)
        .expect("write ze.rs");
}
