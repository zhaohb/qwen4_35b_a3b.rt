// Compiles every kernel module listed in SPECS with `ocloc -device ptl` and embeds the native binaries.
// Each (module, -D variant) is its own binary. The ocloc/IGC driver version is stamped into the crate
// (Q4_OCLOC_VERSION) so caches and the server fingerprint change with the toolchain.
use std::{env, fs, path::PathBuf, process::Command};

struct Spec {
    name: &'static str,
    src: &'static str,
    defines: &'static [&'static str],
    /// Extra compiler options (e.g. the 256-register mode for the DPAS kernels).
    extra: &'static str,
}

const SPECS: &[Spec] = &[
    Spec { name: "probe", src: "probe/probe.cl", defines: &[], extra: "" },
    Spec { name: "gemv_r1", src: "probe/gemv.cl", defines: &["ROWS=1"], extra: "" },
    Spec { name: "gemv_r2", src: "probe/gemv.cl", defines: &["ROWS=2"], extra: "" },
    Spec { name: "gemv_r4", src: "probe/gemv.cl", defines: &["ROWS=4"], extra: "" },
    Spec { name: "moe_r1", src: "probe/moe.cl", defines: &["ROWS=1", "DECODE=1"], extra: "" },
    Spec { name: "moe_r2", src: "probe/moe.cl", defines: &["ROWS=2", "DECODE=1"], extra: "" },
    Spec { name: "moe_r4", src: "probe/moe.cl", defines: &["ROWS=4", "DECODE=1"], extra: "" },
    Spec { name: "moe_r2_byte", src: "probe/moe.cl", defines: &["ROWS=2", "DECODE=0"], extra: "" },
    Spec { name: "dpas", src: "probe/dpas.cl", defines: &[], extra: "" },
    Spec { name: "qwen4_decode", src: "decode/qwen4.cl", defines: &[], extra: "" },
    // 256 registers per thread, as c0ven builds its DPAS modules: the GEMM tiles' accumulators need them
    Spec { name: "qwen4_prefill", src: "prefill/qwen4p.cl", defines: &[], extra: "" },
    Spec { name: "qwen4_mtp", src: "mtp/qwen4mtp.cl", defines: &[], extra: "" },
    Spec { name: "qwen4_vision", src: "vision/qwen4v.cl", defines: &[], extra: "" },
    // routed experts in GPTQ int4 / BF16 and the BF16 PLE table (int4 checkpoint)
    Spec { name: "qwen4_moe", src: "moe/qwen4moe.cl", defines: &[], extra: "" },
    Spec { name: "qwen4_moe_xmx", src: "moe/qwen4moe_xmx.cl", defines: &[], extra: "-cl-intel-256-GRF-per-thread" },
    // 8-bit KV cache (Q4_KV8): the attention KV writers / readers on Q8_0 cells
    Spec { name: "qwen4_decode_kv8", src: "decode/qwen4.cl", defines: &["KV8=1"], extra: "" },
    Spec { name: "qwen4_prefill_kv8", src: "prefill/qwen4p.cl", defines: &["KV8=1"], extra: "" },
    Spec { name: "qwen4_prefill_xmx_kv8", src: "prefill/qwen4p.cl", defines: &["KV8=1"], extra: "-cl-intel-256-GRF-per-thread" },
    // the same source with 256 registers per thread for the DPAS kernels (c0ven builds its DPAS modules so): the
    // GEMM tiles' accumulators need them, while the latency-bound kernels prefer the default occupancy
    Spec { name: "qwen4_prefill_xmx", src: "prefill/qwen4p.cl", defines: &[], extra: "-cl-intel-256-GRF-per-thread" },
    // GEMM tile variants for tuning (Q4_PF_GEMM): 8 sub-groups along n / 4x4 tiles / 16x1 tiles
    Spec { name: "qwen4_prefill_xmx_g8", src: "prefill/qwen4p.cl", defines: &["GSG=8"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_t44", src: "prefill/qwen4p.cl", defines: &["TM=4", "TN=4"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_k32", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_k32g8", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=8"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_k32g16", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=16"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_k32g8p4", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=8", "PF_DIST=4"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_k32g8p1", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=8", "PF_DIST=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_noa", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=16", "G2_NOA=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_nob", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=16", "G2_NOB=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_noab", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=16", "G2_NOA=1", "G2_NOB=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_prefill_xmx_t161", src: "prefill/qwen4p.cl", defines: &["TM=16", "TN=1"], extra: "-cl-intel-256-GRF-per-thread" },
];

const DEVICE: &str = "ptl";
// -cl-fp32-correctly-rounded-divide-sqrt: match torch's division/sqrt. Denormals are kept (no
// -cl-denorms-are-zero): FP8/E8M0 decode produces subnormals that must survive.
const OPTIONS: &str = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
// Stateless addressing so one buffer may exceed 4 GB (the n-gram table is 21 GB).
const INTERNAL: &str = "-cl-intel-greater-than-4GB-buffer-required";

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../kernels");
    let root = root.canonicalize().expect("kernels/ dir");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("bin");
    fs::create_dir_all(&out).unwrap();
    println!("cargo:rerun-if-changed={}", root.display());

    let ver = Command::new("ocloc").args(["query", "OCL_DRIVER_VERSION"]).output().expect("ocloc in PATH");
    let ver = String::from_utf8_lossy(&ver.stdout).lines().last().unwrap_or("unknown").trim().to_string();
    println!("cargo:rustc-env=Q4_OCLOC_VERSION={ver}");

    let mut code = String::new();
    for s in SPECS {
        let src = root.join(s.src);
        let mut opts = format!("{OPTIONS} {} -I{}", s.extra, root.join("include").display());
        for d in s.defines {
            opts.push_str(" -D");
            opts.push_str(d);
        }
        let dir = out.join(s.name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let st = Command::new("ocloc")
            .args(["compile", "-q", "-file"])
            .arg(&src)
            .args(["-device", DEVICE, "-options", &opts, "-internal_options", INTERNAL, "-output", s.name, "-out_dir"])
            .arg(&dir)
            .output()
            .expect("run ocloc");
        if !st.status.success() {
            panic!(
                "ocloc failed for {}:\n{}\n{}",
                s.name,
                String::from_utf8_lossy(&st.stdout),
                String::from_utf8_lossy(&st.stderr)
            );
        }
        let bin = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.extension().is_some_and(|x| x == "bin"))
            .unwrap_or_else(|| panic!("no .bin produced for {}", s.name));
        let ident = s.name.to_uppercase().replace('-', "_");
        code.push_str(&format!("pub static {ident}: &[u8] = include_bytes!({:?});\n", bin.display().to_string()));
    }
    fs::write(PathBuf::from(env::var("OUT_DIR").unwrap()).join("kernels.rs"), code).unwrap();
}
