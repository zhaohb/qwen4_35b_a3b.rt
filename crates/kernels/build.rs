// Compiles every kernel module listed in SPECS and embeds the native binaries.
// Linux: `ocloc -device ptl`. Windows (no ocloc with the driver): the driver's own OpenCL compiler (OpenCL.dll,
// clBuildProgram with the same options), whose program binary is the native GPU binary Level Zero loads.
// Each (module, -D variant) is its own binary. The compiler version is stamped into the crate
// (Q4_OCLOC_VERSION) so caches and the server fingerprint change with the toolchain.
use std::{env, fs, path::Path, path::PathBuf, process::Command};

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
    // MoE offload: the int4 expert kernels addressed through a per-layer expert table
    Spec { name: "qwen4_moe_t", src: "moe/qwen4moe.cl", defines: &["ETAB=1"], extra: "" },
    Spec { name: "qwen4_moe_xmx_t", src: "moe/qwen4moe_xmx.cl", defines: &["ETAB=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_moe_t_g32", src: "moe/qwen4moe.cl", defines: &["ETAB=1", "GQ=32"], extra: "" },
    Spec { name: "qwen4_moe_xmx_t_g32", src: "moe/qwen4moe_xmx.cl", defines: &["ETAB=1", "GQ=32"], extra: "-cl-intel-256-GRF-per-thread" },
    // OpenVINO int4 checkpoints: dense matrices as Q4A row blocks (WQ4A), asymmetric expert records (ZP)
    Spec { name: "qwen4_decode_kv8_q4a", src: "decode/qwen4.cl", defines: &["KV8=1", "WQ4A=1"], extra: "" },
    Spec { name: "qwen4_decode_kv8_ring_q4a", src: "decode/qwen4.cl", defines: &["KV8=1", "IKRAW_RING=4096", "WQ4A=1"], extra: "" },
    Spec { name: "qwen4_prefill_kv8_q4a", src: "prefill/qwen4p.cl", defines: &["KV8=1", "WQ4A=1"], extra: "" },
    Spec { name: "qwen4_prefill_kv8_ring_q4a", src: "prefill/qwen4p.cl", defines: &["KV8=1", "IKRAW_RING=4096", "WQ4A=1"], extra: "" },
    Spec { name: "qwen4_prefill_gemm_q4a", src: "prefill/qwen4p.cl", defines: &["DPAS_K32=1", "GSG=16", "WQ4A=1"], extra: "-cl-intel-256-GRF-per-thread" },
    Spec { name: "qwen4_mtp_q4a", src: "mtp/qwen4mtp.cl", defines: &["WQ4A=1"], extra: "" },
    Spec { name: "qwen4_moe_t_zp", src: "moe/qwen4moe.cl", defines: &["ETAB=1", "ZP=1"], extra: "" },
    Spec { name: "qwen4_moe_xmx_t_zp", src: "moe/qwen4moe_xmx.cl", defines: &["ETAB=1", "ZP=1"], extra: "-cl-intel-256-GRF-per-thread" },
    // 8-bit KV cache (Q4_KV8): the attention KV writers / readers on Q8_0 cells
    Spec { name: "qwen4_decode_kv8", src: "decode/qwen4.cl", defines: &["KV8=1"], extra: "" },
    Spec { name: "qwen4_prefill_kv8", src: "prefill/qwen4p.cl", defines: &["KV8=1"], extra: "" },
    // the KV cache in CPU memory (Q4_KV_CPU): KV8 with the indexer's raw keys in a ring
    Spec { name: "qwen4_decode_kv8_ring", src: "decode/qwen4.cl", defines: &["KV8=1", "IKRAW_RING=4096"], extra: "" },
    Spec { name: "qwen4_prefill_kv8_ring", src: "prefill/qwen4p.cl", defines: &["KV8=1", "IKRAW_RING=4096"], extra: "" },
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

    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let cl = if windows { Some(opencl::Compiler::new()) } else { None };
    let ver = match &cl {
        Some(c) => c.version.clone(),
        None => {
            let ver = Command::new("ocloc").args(["query", "OCL_DRIVER_VERSION"]).output().expect("ocloc in PATH");
            String::from_utf8_lossy(&ver.stdout).lines().last().unwrap_or("unknown").trim().to_string()
        }
    };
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
        if let Some(c) = &cl {
            let bin = dir.join(format!("{}.bin", s.name));
            c.build(&src, &format!("{opts} {INTERNAL}"), &bin, s.name);
            let ident = s.name.to_uppercase().replace('-', "_");
            code.push_str(&format!("pub static {ident}: &[u8] = include_bytes!({:?});\n", bin.display().to_string()));
            continue;
        }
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

/// The driver's OpenCL compiler, loaded at build time (Windows): the Intel GPU's program binary from
/// clGetProgramInfo(CL_PROGRAM_BINARIES) is the native binary zeModuleCreate takes.
mod opencl {
    use super::Path;
    use std::ffi::{CString, c_char, c_void};
    use std::ptr;

    type Id = *mut c_void;
    type GetPlatformIDs = unsafe extern "system" fn(u32, *mut Id, *mut u32) -> i32;
    type GetDeviceIDs = unsafe extern "system" fn(Id, u64, u32, *mut Id, *mut u32) -> i32;
    type GetDeviceInfo = unsafe extern "system" fn(Id, u32, usize, *mut c_void, *mut usize) -> i32;
    type CreateContext = unsafe extern "system" fn(*const isize, u32, *const Id, *const c_void, *mut c_void, *mut i32) -> Id;
    type CreateProgramWithSource = unsafe extern "system" fn(Id, u32, *const *const c_char, *const usize, *mut i32) -> Id;
    type BuildProgram = unsafe extern "system" fn(Id, u32, *const Id, *const c_char, *const c_void, *mut c_void) -> i32;
    type GetProgramBuildInfo = unsafe extern "system" fn(Id, Id, u32, usize, *mut c_void, *mut usize) -> i32;
    type GetProgramInfo = unsafe extern "system" fn(Id, u32, usize, *mut c_void, *mut usize) -> i32;
    type ReleaseProgram = unsafe extern "system" fn(Id) -> i32;

    const DEVICE_TYPE_GPU: u64 = 1 << 2;
    const DEVICE_NAME: u32 = 0x102B;
    const DRIVER_VERSION: u32 = 0x102D;
    const PROGRAM_BUILD_LOG: u32 = 0x1183;
    const PROGRAM_BINARY_SIZES: u32 = 0x1165;
    const PROGRAM_BINARIES: u32 = 0x1166;

    pub struct Compiler {
        _lib: libloading::Library,
        ctx: Id,
        dev: Id,
        pub version: String,
        create: CreateProgramWithSource,
        build: BuildProgram,
        build_info: GetProgramBuildInfo,
        info: GetProgramInfo,
        release: ReleaseProgram,
    }

    fn info_str(f: GetDeviceInfo, dev: Id, what: u32) -> String {
        let mut buf = vec![0u8; 512];
        let mut n = 0usize;
        unsafe { f(dev, what, buf.len(), buf.as_mut_ptr().cast(), &mut n) };
        String::from_utf8_lossy(&buf[..n.saturating_sub(1)]).into_owned()
    }

    impl Compiler {
        pub fn new() -> Compiler {
            unsafe {
                let lib = libloading::Library::new("OpenCL.dll").expect("OpenCL.dll (installed with the GPU driver)");
                let gp: GetPlatformIDs = *lib.get(b"clGetPlatformIDs\0").unwrap();
                let gd: GetDeviceIDs = *lib.get(b"clGetDeviceIDs\0").unwrap();
                let gi: GetDeviceInfo = *lib.get(b"clGetDeviceInfo\0").unwrap();
                let cc: CreateContext = *lib.get(b"clCreateContext\0").unwrap();
                let mut np = 0u32;
                gp(0, ptr::null_mut(), &mut np);
                let mut plats = vec![ptr::null_mut(); np as usize];
                gp(np, plats.as_mut_ptr(), ptr::null_mut());
                // the first GPU device (the Intel iGPU)
                let mut dev = ptr::null_mut();
                for p in plats {
                    let mut d = ptr::null_mut();
                    if gd(p, DEVICE_TYPE_GPU, 1, &mut d, ptr::null_mut()) == 0 && !d.is_null() {
                        dev = d;
                        break;
                    }
                }
                assert!(!dev.is_null(), "no OpenCL GPU device");
                let version = format!("{} (OpenCL {})", info_str(gi, dev, DEVICE_NAME), info_str(gi, dev, DRIVER_VERSION));
                let mut err = 0i32;
                let ctx = cc(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
                assert!(err == 0 && !ctx.is_null(), "clCreateContext: {err}");
                Compiler {
                    create: *lib.get(b"clCreateProgramWithSource\0").unwrap(),
                    build: *lib.get(b"clBuildProgram\0").unwrap(),
                    build_info: *lib.get(b"clGetProgramBuildInfo\0").unwrap(),
                    info: *lib.get(b"clGetProgramInfo\0").unwrap(),
                    release: *lib.get(b"clReleaseProgram\0").unwrap(),
                    _lib: lib,
                    ctx,
                    dev,
                    version,
                }
            }
        }

        pub fn build(&self, src: &Path, opts: &str, out: &Path, name: &str) {
            let text = CString::new(std::fs::read_to_string(src).expect("kernel source")).unwrap();
            let copts = CString::new(opts).unwrap();
            unsafe {
                let mut err = 0i32;
                let p = (self.create)(self.ctx, 1, &text.as_ptr(), ptr::null(), &mut err);
                assert!(err == 0, "clCreateProgramWithSource {name}: {err}");
                let r = (self.build)(p, 1, &self.dev, copts.as_ptr(), ptr::null(), ptr::null_mut());
                if r != 0 {
                    let mut n = 0usize;
                    (self.build_info)(p, self.dev, PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut n);
                    let mut log = vec![0u8; n];
                    (self.build_info)(p, self.dev, PROGRAM_BUILD_LOG, n, log.as_mut_ptr().cast(), ptr::null_mut());
                    panic!("OpenCL build failed for {name} ({r}):\n{}", String::from_utf8_lossy(&log));
                }
                let mut size = 0usize;
                (self.info)(p, PROGRAM_BINARY_SIZES, std::mem::size_of::<usize>(), (&mut size as *mut usize).cast(), ptr::null_mut());
                let mut bin = vec![0u8; size];
                let mut bp = bin.as_mut_ptr();
                (self.info)(p, PROGRAM_BINARIES, std::mem::size_of::<*mut u8>(), (&mut bp as *mut *mut u8).cast(), ptr::null_mut());
                (self.release)(p);
                std::fs::write(out, &bin).expect("write kernel binary");
            }
        }
    }
}
