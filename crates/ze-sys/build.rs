// Generates the Level Zero bindings from the system headers (libze-dev) and links libze_loader.
use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rustc-link-lib=dylib=ze_loader");
    println!("cargo:rerun-if-changed=wrapper.h");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("ze.rs");
    // Only libclang is installed, not clang's resource headers: take stddef.h etc. from gcc.
    let gcc_inc = std::process::Command::new("gcc").arg("-print-file-name=include").output().expect("gcc");
    let gcc_inc = String::from_utf8_lossy(&gcc_inc.stdout).trim().to_string();
    bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{gcc_inc}"))
        .allowlist_function("ze.*")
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
