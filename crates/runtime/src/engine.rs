//! Eager decode walk (plan P1.5 / P2): one token per step, kernels launched one by one on an in-order
//! immediate list, every op in transformers' order. Correctness first; the replayed list is P3.

use crate::weights::Weights;
use anyhow::{Context, Result};
use model::{LayerKind, ModelDesc};
use ze::{Arg, Buf, CmdList, Gpu, Kernel, MemKind, Module};

#[path = "prefill.rs"]
mod prefill;
#[path = "mtp.rs"]
mod mtp;
#[path = "policy.rs"]
pub mod policy;
pub use mtp::SpecStep;
pub use cache::PrefillPlan;
#[path = "cache.rs"]
mod cache;
#[path = "vision.rs"]
mod vision_tower;

const MAX_SEL: usize = 4096;
/// K split of the 4096 -> 2048 output projections (P0: split 4 is the best at N = 2048).
const OUT_SK: u32 = 4;

fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

struct K<'g> {
    k: Kernel<'g>,
}

/// One split point of the recorded step: the GPU signals `x ready` (event 2i), computes its rows, and waits for
/// the CPU's rows (event 2i+1).
#[derive(Clone)]
enum PointJob {
    Head,
    /// BF16 rows [r0, r1) of a row-major [N][k] weight; x and out are bf16 buffers.
    Bf16 { w: *const u16, x: &'static str, out: &'static str, k: usize, r0: usize, r1: usize },
    /// Rows [r0, r1) of a split-K GEMV over n rows with s slices: fp32 into part[r], zeros into part[j*n + r].
    Sk { w: *const u16, x: &'static str, k: usize, r0: usize, r1: usize, n: usize, s: usize },
    /// Routed experts of layer l: gate_up rows [lo, I) / down rows [lo, H) of each selected expert.
    MoeGu { l: usize, lo: usize },
    /// Shared expert: gate||up rows (bf16 [2si][h]) -> SwiGLU -> down ([h][si]) into sh_out.
    Shared { wgu: *const u16, wdn: *const u16 },
    MoeDn { l: usize, lo: usize },
    /// MoE offload handoff of layer l (after its router): the host makes the selected experts resident.
    Offload { l: usize },
}

/// CPU+GPU split state (plan 4.5).
pub struct Split<'g> {
    pool: crate::cpu::Pool,
    _evp: ze::EventPool<'g>,
    events: Vec<ze::Event<'g>>,
    /// Points in recorded order.
    points: std::cell::RefCell<Vec<PointJob>>,
    /// Rows of the head the GPU computes (multiple of 16); the CPU does [gpu_rows, vocab).
    pub head_gpu_rows: u32,
    /// CPU fraction of the GDN input projection rows (0: not split).
    pub gdn_frac: f64,
    /// CPU fraction of the split-K output projections (GDN out_proj, attention o_proj) and of moe_in.
    pub out_frac: f64,
    pub moe_in_frac: f64,
    /// CPU fraction of the routed experts' gate_up and down rows.
    pub moe_frac: f64,
    /// CPU fraction of the HC down||inject split-K GEMV rows (Q4_SPLIT_HC).
    pub hc_frac: f64,
    /// Shared expert computed by the CPU while the GPU runs the routed experts.
    pub shared_cpu: bool,
    sh_gu: Vec<u16>,
    sh_hf: Vec<f32>,
    xf: Vec<f32>,
    /// Per point kind: (points, wait-for-x seconds, CPU compute seconds, bytes read by the CPU).
    pub stats: std::collections::BTreeMap<&'static str, (u64, f64, f64, f64)>,
}

/// Host side of a sequence slot that is not the current one (see Engine::select_seq).
struct Parked<'g> {
    pos: u32,
    history: Vec<u32>,
    rope_tab: Vec<[u32; 3]>,
    rope_end: u32,
    req_media: Vec<(usize, usize, usize, u64)>,
    cur_media: Vec<(usize, usize, usize, u64)>,
    grid_ctx: usize,
    reg: Option<CmdList<'g>>,
    mtp_reg: Option<CmdList<'g>>,
    vreg: Vec<Option<(CmdList<'g>, Vec<prefill::VJob>)>>,
}

pub struct Engine<'g> {
    gpu: &'g Gpu,
    pub m: ModelDesc,
    w: Weights<'g>,
    kern: std::collections::HashMap<&'static str, K<'g>>,
    /// Dropped after the kernels created from it (fields drop in declaration order).
    _module: Module<'g>,
    /// Expert / PLE kernels of the non-MXFP8 formats (int4 checkpoint).
    _module_moe: Module<'g>,
    /// MoE offload (Q4_OFFLOAD=1): the expert-table kernels and the expert store.
    _module_off: Option<Module<'g>>,
    /// Q4A checkpoints: the BF16 decode build, for their BF16 matrices' hc_up_mix (*_bf, see Engine::bfk).
    _module_bf: Option<Module<'g>>,
    off: Option<crate::offload::Offload<'g>>,
    /// KV cache in process memory (Q4_KV_CPU=1): the attention K / V in host stores, staged per layer.
    kv: Option<crate::kvcpu::KvCpu<'g>>,
    /// The token embedding in process memory (with the offload): a step's rows are staged in `emb_stage` and the
    /// embed kernels read row t through `emb_ctl` (token = t).
    emb_cpu: Option<Vec<u8>>,
    list: CmdList<'g>,
    bufs: std::collections::HashMap<&'static str, Buf<'g>>,
    /// Per layer persistent state, one copy per sequence slot back to back (`nseq` slots; the running code uses
    /// slot `seq` through `sp` / `ssz`).
    conv_state: Vec<Option<Buf<'g>>>,
    rec_state: Vec<Option<Buf<'g>>>,
    kcache: Vec<Option<Buf<'g>>>,
    vcache: Vec<Option<Buf<'g>>>,
    ikraw: Vec<Option<Buf<'g>>>,
    ikc: Vec<Option<Buf<'g>>>,
    ple_hist: Buf<'g>,
    empty_hist: Vec<u32>,
    /// Sequence slots (continuous batching): count, the current one, the parked host state of the others.
    pub nseq: usize,
    pub seq: usize,
    parked: Vec<Option<Parked<'g>>>,
    /// Continuous batching: the sequence slot of every row of the batch step being emitted (None otherwise).
    batch_rows: std::cell::RefCell<Option<Vec<usize>>>,
    /// Recorded batch steps: (row slots, list, verify-split points), most recently used last.
    blists: Vec<(Vec<usize>, CmdList<'g>, Vec<prefill::VJob>, bool)>,
    /// The batch step being emitted keeps every row's logits (blogits).
    batch_logits: std::cell::Cell<bool>,
    inv_freq: Vec<f32>,
    pub pos: u32,
    history: Vec<u32>,
    /// Speculative step policy (MTP drafts per step).
    pub policy: policy::DraftPolicy,
    /// MTP draft head vocabulary (low ids; 0 = all) and the one of the last draft head run.
    draft_dv: std::cell::Cell<u32>,
    draft_dv_last: std::cell::Cell<u32>,
    ngram_mult: Vec<i64>,
    ngram_off: Vec<i64>,
    ngram_vocab: Vec<i64>,
    pub max_ctx: usize,
    /// Profiling: one timestamp event per launch, summed per kernel name after each step.
    prof_pool: Option<ze::EventPool<'g>>,
    prof_events: Vec<ze::Event<'g>>,
    prof_names: std::cell::RefCell<Vec<&'static str>>,
    /// Hang probe (Q4_HANG_PROBE=1): a completion event on every immediate-list launch, with its name and arguments,
    /// so a synchronisation that times out names the first launch that has not finished.
    probe: Option<(ze::EventPool<'g>, Vec<ze::Event<'g>>)>,
    /// Windows decode: signalled when the step's PLE rows are staged (read after the submit; Q4_PLE_OVERLAP=0: off).
    ple_ev: Option<(ze::Event<'g>, ze::EventPool<'g>)>,
    probe_log: std::cell::RefCell<Vec<(&'static str, String)>>,
    pub prof: std::collections::BTreeMap<&'static str, (u64, f64)>,
    /// Q4_TIMELINE=1: idle gaps between consecutive kernels per (previous, next) kernel name (count, ns), and the
    /// steps' GPU span / busy totals (steps, span ns, busy ns).
    pub timeline: std::collections::BTreeMap<(&'static str, &'static str), (u64, f64)>,
    pub timeline_tot: (u64, f64, f64),
    /// Q4_TIMELINE=1: host phases of the decode steps (count, ms) and the end of the last step.
    pub host_phases: std::cell::RefCell<std::collections::BTreeMap<&'static str, (u64, f64)>>,
    host_last: std::cell::Cell<Option<std::time::Instant>>,
    /// Q4_SPEC_TIMES=1: wall ms and count per speculative-step stage (drafts, verify, keep, catchup, plain).
    pub spec_times: std::cell::RefCell<std::collections::BTreeMap<&'static str, (u64, f64)>>,
    /// The same per (kernel, first two u32 arguments) (--profile; shown with Q4_PROF_SHAPES=1).
    pub prof_shape: std::collections::BTreeMap<(&'static str, u32, u32), (u64, f64)>,
    prof_shapes: std::cell::RefCell<Vec<(u32, u32)>>,
    rec_shapes: Vec<(u32, u32)>,
    /// Use the P2 byte-wise MoE kernels (reference for A/B checks).
    pub moe_v1: bool,
    /// Graph replay (plan 4.0): the step's launches recorded once into a regular command list and replayed;
    /// per-step inputs (control block, RoPE tables, n-gram rows) are written by the host before each submit.
    pub replay: bool,
    /// int8 lm_head (None: BF16 head, `Q4_HEAD_BF16`).
    head_i8: Option<crate::weights::HeadI8<'g>>,
    reg: Option<CmdList<'g>>,
    /// CPU+GPU split (plan 4.5), off unless enabled.
    split: Option<Split<'g>>,
    /// Chunked prefill (P4), off unless enabled.
    prefill: Option<prefill::Prefill<'g>>,
    /// MTP head (P8), off unless enabled.
    mtp: Option<mtp::Mtp<'g>>,
    /// Prefix cache checkpoints (P5).
    ckpt: cache::Cache<'g>,
    /// Vision tower (P7), off unless enabled.
    vis: Option<vision_tower::Vision<'g>>,
    /// M-RoPE (t, h, w) positions of the current prompt's tokens (P7; empty without images: position = index) and
    /// the text position after them (generated tokens continue from it).
    rope_tab: Vec<[u32; 3]>,
    rope_end: u32,
    /// Image token spans of the prompt: (first index, tokens, first row of `media_emb`, content hash), and the
    /// spans whose KV the engine currently holds (prefix-cache validity).
    req_media: Vec<(usize, usize, usize, u64)>,
    cur_media: Vec<(usize, usize, usize, u64)>,
    media_emb: Option<Buf<'g>>,
    /// Context covered by the recorded lists' indexer grids (empty work-groups past the context exit, but at a
    /// 1M max context they cost ~5 ms per step): a power-of-two bucket >= 8192, re-recorded when exceeded.
    grid_ctx: std::cell::Cell<usize>,
    /// Set while a verify chunk is emitted (per-row heads).
    verify_mode: std::cell::Cell<bool>,
    /// Split points of the verify list last run (their events are reset after it).
    vpoints_used: std::cell::Cell<usize>,
    /// hc_down_act_sk folded into the up/mix kernel (Q4_UPMIX_V1=1: separate kernels).
    upmix_sk: bool,
    /// Output columns per hc_up_mix_sk work-group (Q4_UPMIX_COLS: 4, 8 or 16).
    upmix_cols: u32,
    /// K slices of the decode out_proj / o_proj GEMV (Q4_OUT_SK, default OUT_SK) and of the hyper-connection
    /// down||inject GEMV feeding hc_up_mix_sk (Q4_HC_SK, default hc).
    pub(crate) out_sk: u32,
    hc_sk: u32,
    /// moe_combine folded into the following inject+norm (Q4_COMBINE_V1=1: separate kernel).
    combine_in_inject: bool,
    recording: std::cell::Cell<bool>,
    rec_names: Vec<&'static str>,
    fence: ze::Fence<'g>,
}

impl<'g> Engine<'g> {
    pub fn new(gpu: &'g Gpu, m: ModelDesc, w: Weights<'g>, max_ctx: usize) -> Result<Engine<'g>> {
        Self::new_seqs(gpu, m, w, max_ctx, 1)
    }

    /// An engine with `nseq` sequence slots of `max_ctx` positions each (per-sequence state and KV per slot).
    pub fn new_seqs(gpu: &'g Gpu, m: ModelDesc, mut w: Weights<'g>, max_ctx: usize, nseq: usize) -> Result<Engine<'g>> {
        anyhow::ensure!(nseq >= 1, "at least one sequence slot");
        let c = &m.cfg;
        let kv8 = kv8();
        // where the KV cache lives, once per process: by default CPU memory with the MoE offload at 32K+ contexts
        // (its 8-bit cells' GPU budget then goes to T0: 128K, 2 GB, gave 92 -> 117 experts per layer and 5-11%
        // faster decode), when the stores fit the free physical memory
        let _ = KV_MODE.get_or_init(|| {
            let n_attn = m.layers.iter().filter(|k| **k == LayerKind::Attn).count();
            let need = 2 * (n_attn + 1) * nseq * max_ctx * c.num_key_value_heads as usize * kv_row_bytes(c.head_dim as usize);
            let fits = crate::kvcpu::avail_phys().is_none_or(|a| (need as u64) + (4u64 << 30) <= a);
            let auto = w.offload.is_some() && kv8 && max_ctx >= 32768 && fits;
            let mode = env_kv_mode(auto);
            if auto && mode != KvMode::Gpu && std::env::var("Q4_KV_CPU").is_err() {
                eprintln!("offload: KV cache in CPU memory ({:.2} GB for {max_ctx} positions; the default at 32K+ contexts, Q4_KV_CPU=0 keeps it on the GPU)", need as f64 / 1e9);
            }
            mode
        });
        let q4a = !w.q4a.is_empty();
        anyhow::ensure!(!q4a || kv8, "OpenVINO int4 checkpoints use the 8-bit KV cache: unset Q4_KV8=0");
        let module = match (kv8, kv_cpu_mode(), q4a) {
            (_, KvMode::Cpu | KvMode::CpuCheck, true) => gpu.module(kernels::QWEN4_DECODE_KV8_RING_Q4A, "qwen4_decode_kv8_ring_q4a")?,
            (true, _, true) => gpu.module(kernels::QWEN4_DECODE_KV8_Q4A, "qwen4_decode_kv8_q4a")?,
            (_, KvMode::Cpu | KvMode::CpuCheck, _) => gpu.module(kernels::QWEN4_DECODE_KV8_RING, "qwen4_decode_kv8_ring")?,
            (true, _, _) => gpu.module(kernels::QWEN4_DECODE_KV8, "qwen4_decode_kv8")?,
            (false, _, _) => gpu.module(kernels::QWEN4_DECODE, "qwen4_decode")?,
        };
        let names = [
            "embed", "gemv_bf16", "rmsnorm", "hc_down_act", "hc_mix", "hc_inject", "gdn_conv", "gdn_recur",
            "gdn_gated_norm", "attn_q_prep", "attn_kv_prep", "idx_prep", "idx_score", "idx_select", "idx_select_v2", "attn_decode", "attn_pv",
            "moe_route", "moe_gate_up", "moe_act", "moe_down", "moe_combine", "silu_mul", "ple_gather", "ple_gate",
            "ple_conv", "argmax", "moe_gate_up_v2", "moe_down_v2", "gemv_i8_head", "moe_gate_up_act", "moe_down_h", "gemv_hcnorm_sk", "gemv_hcnorm_slm", "hc_inject_norm", "hc_inject_norm_ws", "hc_inject_norm_moe", "hc_up_mix", "hc_up_mix_sk", "gdn_conv_recur", "gdn_conv_recur_v2", "gemv_i8_head_amax", "argmax_final", "gemv_bf16_sk", "hc_down_act_sk", "hc_inject_sk", "moe_route_v2", "moe_route_v3",
        ];
        let mut kern = std::collections::HashMap::new();
        for n in names {
            kern.insert(n, K { k: module.kernel(n)? });
        }
        if q4a {
            for n in ["ple_gather_i8", "attn_qk_part", "attn_softmax", "attn_pv_part", "attn_pv_fin"] {
                kern.insert(n, K { k: module.kernel(n)? });
            }
        }
        let module_bf = if q4a {
            let mb = gpu.module(kernels::QWEN4_DECODE_KV8, "qwen4_decode_kv8_bf")?;
            for (alias, n) in [("hc_up_mix_sk_bf", "hc_up_mix_sk"), ("hc_up_mix_bf", "hc_up_mix")] {
                kern.insert(alias, K { k: mb.kernel(n)? });
            }
            Some(mb)
        } else {
            None
        };
        let module_moe = gpu.module(kernels::QWEN4_MOE, "qwen4_moe")?;
        for n in ["moe_gate_up_act_i4", "moe_down_h_i4", "moe_gate_up_act_bf", "moe_down_h_bf", "ple_gather_bf16"] {
            kern.insert(n, K { k: module_moe.kernel(n)? });
        }
        let emb_cpu = w.cpu.remove("model.language_model.embed_tokens.weight");
        let kv = if kv_cpu_mode() == KvMode::Gpu {
            None
        } else {
            anyhow::ensure!(w.offload.is_some(), "Q4_KV_CPU=1 needs the MoE offload (Q4_OFFLOAD=1)");
            anyhow::ensure!(kv8, "Q4_KV_CPU=1 keeps an 8-bit KV cache: unset Q4_KV8=0");
            let (nkv, hd) = (c.num_key_value_heads as usize, c.head_dim as usize);
            let per_row = (c.indexer_budget + c.indexer_compress_ratio) as usize;
            let k = crate::kvcpu::KvCpu::new(gpu, m.layers.len() + 1, nkv, kv_row_bytes(hd), max_ctx, nseq, per_row)?;
            let n_attn = m.layers.iter().filter(|k| **k == LayerKind::Attn).count();
            let need = 2 * (n_attn + 1) * nseq * max_ctx * nkv * kv_row_bytes(hd);
            if let Some(a) = crate::kvcpu::avail_phys() {
                // the stores (with the MTP layer's) and ~4 GB for everything else that is not GPU memory yet
                anyhow::ensure!((need as u64) + (4u64 << 30) <= a, "Q4_KV_CPU=1: the KV stores need {:.2} GB, {:.2} GB of physical memory are free: lower --max-ctx or --slots", need as f64 / 1e9, a as f64 / 1e9);
            }
            for (l, kind) in m.layers.iter().enumerate() {
                if *kind == LayerKind::Attn {
                    k.add_layer(l)?;
                }
            }
            k.ensure_pers(gpu, 1)?;
            Some(k)
        };
        let (module_off, off) = match w.offload.as_ref() {
            Some(src) => {
                let mo = if src.asym {
                    gpu.module(kernels::QWEN4_MOE_T_ZP, "qwen4_moe_t_zp")?
                } else if src.group == 32 {
                    gpu.module(kernels::QWEN4_MOE_T_G32, "qwen4_moe_t_g32")?
                } else {
                    gpu.module(kernels::QWEN4_MOE_T, "qwen4_moe_t")?
                };
                for n in ["moe_gate_up_act_i4_t", "moe_down_h_i4_t"] {
                    let k = mo.kernel(n)?;
                    k.set_indirect_access()?; // the experts are read through the table
                    kern.insert(n, K { k });
                }
                // every layer's router rows (the first rows of its moe_in group), for the early routing
                // (the MTP layer's only when it is loaded)
                let routers = if !w.routers_bf16.is_empty() {
                    // Q4A routers: their BF16 copies in process memory (the MTP layer's when it is loaded)
                    (0..src.nl).map(|l| w.routers_bf16.get(l).map_or(0, |r| r.as_ptr() as usize)).collect()
                } else {
                    (0..src.nl)
                        .map(|l| if l < src.nt { w.group(&format!("model.language_model.layers.{l}.moe_in")).map(|p| p as usize) } else { Ok(w.group("mtp.layers.0.moe_in").map_or(0, |p| p as usize)) })
                        .collect::<Result<Vec<_>>>()?
                };
                let off = crate::offload::Offload::new(gpu, src, routers, c.hidden_size as usize)?;
                (Some(mo), Some(off))
            }
            None => (None, None),
        };
        let h = c.hidden_size as usize;
        let hc = c.hc_count as usize;
        let mut bufs = std::collections::HashMap::new();
        // Buffers the host reads or writes (per-step inputs, the CPU split's operands, logits / argmax) are shared
        // USM. Q4_SCRATCH_DEVICE=1 puts the GPU-only scratch in device USM: no gain measured, and with it the old
        // hc_down_act/hc_up_mix pair gave a different (wrong) output reproducibly, so everything stays shared.
        const HOST_SIDE: &[&str] = &["ctl", "cs", "sn", "csb", "snb", "ple_rows", "nanf", "amax", "amax_v", "amax_i", "logits", "mixed", "gated", "attn",
            "gdn_in", "attn_in", "moe_in", "part", "hh", "ydown", "ids", "wts", "sh_out"];
        let all_shared = !std::env::var("Q4_SCRATCH_DEVICE").is_ok_and(|v| v == "1");
        let mut b = |name: &'static str, bytes: usize| -> Result<()> {
            let kind = if all_shared || HOST_SIDE.contains(&name) { MemKind::Shared } else { MemKind::Device };
            bufs.insert(name, gpu.alloc(kind, bytes.max(64), 256)?);
            Ok(())
        };
        let conv_ch = (2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim) as usize;
        let vd = (c.linear_num_value_heads * c.linear_value_head_dim) as usize;
        b("ctl", 64)?;
        b("nanf", 64)?;
        b("part", 65536 * 4)?;
        b("amax_v", 65536 * 4)?;
        b("amax_i", 65536 * 4)?;
        b("gdn_in", 16384 * 2)?;
        b("attn_in", 16384 * 2)?;
        b("moe_in", 4096 * 2)?;
        b("R", hc * h * 2)?;
        b("n", hc * h * 2)?;
        b("t", c.hc_lowrank as usize * 2)?;
        b("u", hc * h * 2)?;
        b("mixed", h * 2)?;
        b("inj_raw", 64)?;
        b("inj", 64)?;
        b("o", h * 2)?;
        b("qkv", conv_ch * 2)?;
        b("z", vd * 2)?;
        b("gb", 64 * 2)?;
        b("ga", 64 * 2)?;
        b("conv", conv_ch * 2)?;
        b("core", vd * 2)?;
        b("gated", vd * 2)?;
        let nh = c.num_attention_heads as usize;
        let hd = c.head_dim as usize;
        let nkv = c.num_key_value_heads as usize;
        b("qg", 2 * nh * hd * 2)?;
        b("kraw", nkv * hd * 2)?;
        b("vraw", nkv * hd * 2)?;
        b("qout", nh * hd * 2)?;
        b("gate", nh * hd * 2)?;
        b("idxqk", ((c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim) as usize * 2)?;
        b("iq", (c.indexer_n_heads * c.indexer_head_dim) as usize * 2)?;
        b("score", max_ctx / 4 * 4 + 64)?;
        b("score_scr", max_ctx / 4 * 4 + 64)?;
        b("sel", MAX_SEL * 4)?;
        b("pscr", nh * MAX_SEL * 4)?;
        b("attn", nh * hd * 2)?;
        b("cs", 64 * 2)?;
        b("sn", 64 * 2)?;
        b("csb", 64 * 2)?;
        b("snb", 64 * 2)?;
        let ne = c.num_experts as usize;
        let k = c.num_experts_per_tok as usize;
        let mi = c.moe_intermediate_size as usize;
        let si = c.shared_expert_intermediate_size as usize;
        b("rlogits", ne * 2)?;
        b("ids", 64)?;
        b("wts", 64)?;
        b("gu", k * 2 * mi * 2)?;
        b("hh", k * mi * 2)?;
        b("ydown", k * h * 2)?;
        b("sh_g", si * 2)?;
        b("sh_u", si * 2)?;
        b("sh_h", si * 2)?;
        b("sh_out", h * 2)?;
        b("sg", 64)?;
        b("moe_out", h * 2)?;
        b("ple_rows", 16 * 8)?;
        b("emb_stage", h * 2)?;
        b("emb_ctl", 16)?;
        // mapped PLE table: the step's 16 rows (and scales) staged here, gathered through the ids 0..15
        let (prb, psb) = w.ple_map.as_ref().map_or((64, 64), |pm| (16 * pm.row_bytes, (16 * pm.scale_bytes).max(64)));
        b("ple_stage", prb)?;
        b("ple_stage_s", psb)?;
        b("ple_ids", 16 * 8)?;
        b("ple_emb", c.ple_embed_dim as usize * 2)?;
        b("ple_key", hc * h * 2)?;
        b("ple_keyn", hc * h * 2)?;
        b("ple_val", h * 2)?;
        b("ple_qn", hc * h * 2)?;
        b("ple_gated", hc * h * 2)?;
        b("ple_normed", hc * h * 2)?;
        b("logits", c.vocab_size as usize * 2)?;
        b("amax", 64)?;
        b("blogits", 8 * c.vocab_size as usize * 2)?;
        let mut conv_state = vec![];
        let mut rec_state = vec![];
        let mut kcache = vec![];
        let mut vcache = vec![];
        let mut ikraw = vec![];
        let mut ikc = vec![];
        for kind in &m.layers {
            match kind {
                LayerKind::Gdn => {
                    let cs = gpu.alloc(MemKind::Shared, nseq * 2 * 3 * conv_ch * 2, 256)?;
                    let rs = gpu.alloc(MemKind::Shared, nseq * c.linear_num_value_heads as usize * 128 * 128 * 4, 256)?;
                    conv_state.push(Some(cs));
                    rec_state.push(Some(rs));
                    kcache.push(None);
                    vcache.push(None);
                    ikraw.push(None);
                    ikc.push(None);
                }
                LayerKind::Attn => {
                    conv_state.push(None);
                    rec_state.push(None);
                    match kv_cpu_mode() {
                        KvMode::Gpu => {
                            kcache.push(Some(gpu.alloc(MemKind::Device, nseq * max_ctx * nkv * kv_row_bytes(hd), 256)?));
                            vcache.push(Some(gpu.alloc(MemKind::Device, nseq * max_ctx * nkv * kv_row_bytes(hd), 256)?));
                        }
                        KvMode::Cpu => {
                            kcache.push(None);
                            vcache.push(None);
                        }
                        KvMode::CpuCheck => {
                            kcache.push(Some(gpu.alloc(MemKind::Shared, nseq * max_ctx * nkv * kv_row_bytes(hd), 256)?));
                            vcache.push(Some(gpu.alloc(MemKind::Shared, nseq * max_ctx * nkv * kv_row_bytes(hd), 256)?));
                        }
                    }
                    ikraw.push(Some(ikraw_alloc(gpu, nseq, max_ctx)?));
                    ikc.push(Some(gpu.alloc(MemKind::Device, nseq * (max_ctx / 4 + 1) * 128 * 2, 256)?));
                }
            }
        }
        let ple_hist = gpu.alloc(MemKind::Shared, nseq * 9 * hc * h * 2, 256)?;
        // inv_freq = 1 / base^(arange(0, rot, 2) / rot), float32 like torch.
        let rot = (c.head_dim as f64 * c.partial_rotary_factor) as usize;
        let base = c.rope_parameters.rope_theta as f32;
        let inv_freq: Vec<f32> = (0..rot / 2).map(|i| 1.0f32 / base.powf((2 * i) as f32 / rot as f32)).collect();
        let read_i64 = |name: &str| -> Result<Vec<i64>> {
            let s = w.dense.get(name).with_context(|| name.to_string())?;
            Ok(w.bytes(s).chunks(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let pe = format!("model.language_model.layers.{}.ple.ple_embedding", m.ple_layer);
        let ngram_mult = read_i64(&format!("{pe}.layer_multipliers"))?;
        let ngram_off = read_i64(&format!("{pe}.ngram_heads_offsets"))?;
        let ngram_vocab = read_i64(&format!("{pe}.ngram_heads_vocab_sizes"))?;
        let list = gpu.immediate_list()?;
        let hc_default = c.hc_count;
        let mut e = Engine {
            gpu, m, w, _module: module, _module_moe: module_moe, _module_off: module_off, _module_bf: module_bf, off, kv, emb_cpu, kern, list, bufs, conv_state, rec_state, kcache, vcache, ikraw, ikc, ple_hist, empty_hist: vec![],
            nseq, seq: 0, parked: (0..nseq).map(|_| None).collect(), batch_rows: std::cell::RefCell::new(None), blists: vec![], batch_logits: std::cell::Cell::new(false),
            inv_freq, pos: 0, history: vec![], policy: policy::DraftPolicy::new(), draft_dv: std::cell::Cell::new(std::env::var("Q4_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(32768)), draft_dv_last: std::cell::Cell::new(32768), ngram_mult, ngram_off, ngram_vocab, max_ctx,
            prof_pool: None, prof_events: vec![], prof_names: std::cell::RefCell::new(vec![]), prof: Default::default(), timeline: Default::default(), timeline_tot: (0, 0.0, 0.0), host_phases: Default::default(), host_last: std::cell::Cell::new(None), spec_times: Default::default(), prof_shape: Default::default(), prof_shapes: Default::default(), rec_shapes: vec![], probe: None, ple_ev: None, probe_log: std::cell::RefCell::new(vec![]),
            moe_v1: std::env::var("Q4_MOE_V1").is_ok(),
            replay: std::env::var("Q4_EAGER").is_err(),
            head_i8: None,
            reg: None,
            split: None,
            prefill: None,
            mtp: None,
            ckpt: Default::default(),
            vis: None,
            rope_tab: vec![],
            rope_end: 0,
            req_media: vec![],
            cur_media: vec![],
            media_emb: None,
            grid_ctx: std::cell::Cell::new(max_ctx.min(8192)),
            verify_mode: std::cell::Cell::new(false),
            vpoints_used: std::cell::Cell::new(0),
            combine_in_inject: std::env::var("Q4_COMBINE_V1").map_or(true, |v| v != "1"),
            upmix_sk: std::env::var("Q4_UPMIX_V1").map_or(true, |v| v != "1"),
            out_sk: std::env::var("Q4_OUT_SK").ok().and_then(|v| v.parse().ok()).filter(|s| [1, 2, 4, 8].contains(s)).unwrap_or(OUT_SK),
            hc_sk: std::env::var("Q4_HC_SK").ok().and_then(|v| v.parse().ok()).filter(|s| [1, 2, 4, 8, 16].contains(s)).unwrap_or(hc_default),
            upmix_cols: std::env::var("Q4_UPMIX_COLS").ok().and_then(|v| v.parse().ok()).filter(|c| [4, 8, 16].contains(c)).unwrap_or(16),
            recording: std::cell::Cell::new(false),
            rec_names: vec![],
            fence: gpu.fence()?,
        };
        if let Some(parts) = e.w.head_ov.take() {
            // OpenVINO: the checkpoint's own int8 head (a zero point per row)
            let (v, hs) = (e.m.cfg.vocab_size as usize, e.m.cfg.hidden_size as usize);
            e.head_i8 = Some(crate::weights::HeadI8::from_parts(gpu, &parts, v, hs)?);
        } else if std::env::var("Q4_HEAD_BF16").is_err() {
            let t0 = std::time::Instant::now();
            let (v, hs) = (e.m.cfg.vocab_size as usize, e.m.cfg.hidden_size as usize);
            e.head_i8 = Some(crate::weights::HeadI8::quantize(gpu, &e.w, "lm_head.weight", v, hs)?);
            e.w.cpu.remove("lm_head.weight"); // only needed for the int8 head
            eprintln!("int8 lm_head quantised in {:.2} s", t0.elapsed().as_secs_f64());
            if let Ok(dir) = std::env::var("Q4_DUMP_HEAD") {
                // analysis aid: the int8 head and its row scales
                let h = e.head_i8.as_ref().unwrap();
                std::fs::write(format!("{dir}/head_q.i8"), h.q.as_slice::<u8>())?;
                std::fs::write(format!("{dir}/head_scale.f32"), h.scale.as_slice::<u8>())?;
            }
        }
        if cfg!(windows) && e.w.ple_map.is_some() && std::env::var("Q4_PLE_OVERLAP").map_or(true, |v| v != "0") {
            let pool = gpu.event_pool(1, false)?;
            let pool: ze::EventPool<'g> = unsafe { std::mem::transmute(pool) };
            let ev = unsafe { &*(&pool as *const ze::EventPool<'g>) }.event(0)?;
            e.ple_ev = Some((ev, pool));
        }
        if std::env::var("Q4_HANG_PROBE").is_ok_and(|v| v == "1") {
            let pool = gpu.event_pool(65536, false)?;
            let pool: ze::EventPool<'g> = unsafe { std::mem::transmute(pool) };
            let p: &ze::EventPool<'g> = unsafe { &*(&pool as *const ze::EventPool<'g>) };
            let evs = (0..65536).map(|i| p.event(i)).collect::<ze::Result<Vec<_>>>()?;
            e.probe = Some((pool, evs));
            eprintln!("hang probe on: immediate-list launches carry completion events");
        }
        e.reset()?;
        if nseq > 1 {
            // commit the slots' KV pools now: their pages are otherwise faulted in by the first prefill that reaches
            // them (8 slots x 37888 positions, int4: a 27 s first request instead of 0.4 s)
            let t0 = std::time::Instant::now();
            for b in e.kcache.iter().chain(&e.vcache).chain(&e.ikraw).chain(&e.ikc).flatten() {
                e.list.fill(b.ptr, 0, b.size)?;
            }
            e.list.host_sync()?;
            eprintln!("sequence slots: KV pools committed in {:.1} s", t0.elapsed().as_secs_f64());
        }
        Ok(e)
    }

    /// Sequence slot `self.seq`'s part of a per-sequence pool (`nseq` equal parts back to back).
    pub(crate) fn sp(&self, b: &Buf<'g>) -> *mut std::ffi::c_void {
        unsafe { (b.ptr as *mut u8).add(self.seq * (b.size / self.nseq)) as *mut std::ffi::c_void }
    }
    /// Row `t` of the batch step being emitted: its slot's part of a per-sequence pool (else the current slot's).
    pub(crate) fn rsp(&self, b: &Buf<'g>, t: usize) -> *mut std::ffi::c_void {
        match self.batch_rows.borrow().as_ref() {
            Some(r) => unsafe { (b.ptr as *mut u8).add(r[t] * (b.size / self.nseq)) as *mut std::ffi::c_void },
            None => self.sp(b),
        }
    }
    pub(crate) fn in_batch(&self) -> bool {
        self.batch_rows.borrow().is_some()
    }
    /// Tokens of `ids` that sequence slot `s`'s history starts with (the slot choice for a new request).
    pub fn seq_common_prefix(&self, s: usize, ids: &[u32]) -> usize {
        self.seq_pos_hist(s).1.iter().zip(ids).take_while(|(a, b)| a == b).count()
    }
    /// M-RoPE position of index `idx` of sequence slot `s` (current or parked).
    pub(crate) fn seq_rope(&self, s: usize, idx: u32) -> [u32; 3] {
        match (s == self.seq, self.parked[s].as_ref()) {
            (false, Some(p)) => Self::rope_of(&p.rope_tab, p.rope_end, idx),
            (false, None) => [idx; 3],
            _ => self.rope_at(idx),
        }
    }
    /// Appends `tok` to slot `s`'s history (current or parked).
    pub(crate) fn seq_push(&mut self, s: usize, tok: u32) {
        if s == self.seq {
            self.history.push(tok);
        } else if let Some(p) = self.parked[s].as_mut() {
            p.history.push(tok);
        }
    }
    /// Advances slot `s`'s position by `n` (current or parked).
    pub(crate) fn seq_advance(&mut self, s: usize, n: u32) {
        if s == self.seq {
            self.pos += n;
        } else if let Some(p) = self.parked[s].as_mut() {
            p.pos += n;
        }
    }
    /// Position and history of sequence slot `s` (current or parked).
    pub(crate) fn seq_pos_hist(&self, s: usize) -> (u32, &Vec<u32>) {
        if s == self.seq {
            (self.pos, &self.history)
        } else {
            self.parked[s].as_ref().map_or((0, &self.empty_hist), |p| (p.pos, &p.history))
        }
    }
    /// Bytes of one slot's part of a per-sequence pool.
    pub(crate) fn ssz(&self, b: &Buf<'g>) -> usize {
        b.size / self.nseq
    }

    /// Makes sequence slot `s` the current one: the host side of the current slot (position, history, M-RoPE table,
    /// media, its recorded lists, whose arguments point at its state) is parked and slot `s`'s is restored. A slot
    /// never used starts empty (call reset() before its first prefill).
    pub fn select_seq(&mut self, s: usize) -> Result<()> {
        anyhow::ensure!(s < self.nseq, "sequence slot {s} >= {}", self.nseq);
        if s == self.seq {
            return Ok(());
        }
        let cur = Parked {
            pos: self.pos,
            history: std::mem::take(&mut self.history),
            rope_tab: std::mem::take(&mut self.rope_tab),
            rope_end: self.rope_end,
            req_media: std::mem::take(&mut self.req_media),
            cur_media: std::mem::take(&mut self.cur_media),
            grid_ctx: self.grid_ctx.get(),
            reg: self.reg.take(),
            mtp_reg: self.mtp.as_mut().and_then(|m| m.reg.take()),
            vreg: self.prefill.as_mut().map_or(vec![], |p| p.take_verify_lists()),
        };
        self.parked[self.seq] = Some(cur);
        self.seq = s;
        match self.parked[s].take() {
            Some(p) => {
                self.pos = p.pos;
                self.history = p.history;
                self.rope_tab = p.rope_tab;
                self.rope_end = p.rope_end;
                self.req_media = p.req_media;
                self.cur_media = p.cur_media;
                self.grid_ctx.set(p.grid_ctx);
                self.reg = p.reg;
                if let Some(m) = self.mtp.as_mut() {
                    m.reg = p.mtp_reg;
                }
                if let Some(pf) = self.prefill.as_mut() {
                    pf.put_verify_lists(p.vreg);
                }
            }
            None => {
                self.pos = 0;
                self.rope_end = 0;
                self.grid_ctx.set(self.max_ctx.min(8192));
            }
        }
        Ok(())
    }

    /// Zero all sequence state. Every other buffer (scratch, KV, indexer keys) is filled with the byte in
    /// Q4_FILL (default 0) so that no result can depend on what a previous process left in recycled pages;
    /// Q4_FILL_GROUPS (letters s=scratch, k=KV, i=indexer keys) limits the fill for bisecting.
    pub fn reset(&mut self) -> Result<()> {
        let l = &self.list;
        for b in self.conv_state.iter().chain(&self.rec_state).flatten() {
            l.fill(self.sp(b), 0, self.ssz(b))?;
        }
        l.fill(self.sp(&self.ple_hist), 0, self.ssz(&self.ple_hist))?;
        let fill = std::env::var("Q4_FILL").ok().and_then(|v| v.parse::<u8>().ok()).unwrap_or(0) as u32 * 0x0101_0101;
        // KV / indexer caches are only read below pos: filled only for the determinism tests (Q4_FILL), so a 1M-token
        // cache is not committed up front
        let groups = std::env::var("Q4_FILL_GROUPS").unwrap_or_else(|_| if std::env::var("Q4_FILL").is_ok() { "ski".into() } else { "s".into() });
        if groups.contains('s') {
            for b in self.bufs.values() {
                l.fill(b.ptr, fill, b.size)?;
            }
        }
        if groups.contains('k') {
            if let Some(kv) = self.kv.as_ref() {
                kv.fill(b'k');
            }
            for b in self.kcache.iter().chain(&self.vcache).flatten() {
                l.fill(self.sp(b), fill, self.ssz(b))?;
            }
        }
        if groups.contains('i') {
            for b in self.ikraw.iter().chain(&self.ikc).flatten() {
                l.fill(self.sp(b), fill, self.ssz(b))?;
            }
        }
        l.host_sync()?;
        self.pos = 0;
        self.history.clear();
        Ok(())
    }

    fn p(&self, name: &str) -> Arg {
        Arg::Ptr(self.bufs[name].ptr)
    }
    /// Pointer to element `elems` of a bf16 buffer.
    fn ps(&self, name: &str, elems: u32) -> Arg {
        Arg::Ptr(unsafe { (self.bufs[name].ptr as *const u16).add(elems as usize) } as *const std::ffi::c_void)
    }
    fn gp(&self, name: &str) -> Result<Arg> {
        Ok(Arg::Ptr(self.w.group(name)?))
    }
    fn gemv_sk(&self, w: Arg, x: Arg, n: u32, k: u32, s: u32) -> Result<()> {
        self.gemv_sk_rows(w, x, n, k, s, n)
    }
    fn gemv_sk_rows(&self, w: Arg, x: Arg, n: u32, k: u32, s: u32, nr: u32) -> Result<()> {
        self.launch("gemv_bf16_sk", &[w, x, self.p("part"), Arg::U32(n), Arg::U32(k), Arg::U32(s), Arg::U32(nr)], (nr * s).div_ceil(16), 256)
    }
    /// Split-K GEMV whose last `frac` rows the CPU computes (when the split is on).
    /// Returns the partial stride used (rows, a multiple of 64 when split so every slice starts on a 128-byte line).
    fn gemv_sk_split(&self, w: *const std::ffi::c_void, x: &'static str, n: u32, k: u32, s: u32, frac: f64) -> Result<u32> {
        let cpu = ((n as f64 * frac) as u32 / 16) * 16;
        if self.split.is_none() || cpu == 0 {
            self.gemv_sk(Arg::Ptr(w), self.p(x), n, k, s)?;
            return Ok(n);
        }
        let ns = n.div_ceil(64) * 64;
        // the GPU/CPU row boundary on a 128-byte line (64 bf16 rows): a GPU write of a shared line could write back
        // stale bytes over the CPU's rows
        let n_gpu = (n - cpu) / 64 * 64;
        let (ex, ec) = self.split_point(PointJob::Sk { w: w as *const u16, x, k: k as usize, r0: n_gpu as usize, r1: n as usize, n: ns as usize, s: s as usize });
        self.x_ready(ex)?;
        self.gemv_sk_rows(Arg::Ptr(w), self.p(x), ns, k, s, n_gpu)?;
        self.target().wait_events(&[ec])?;
        Ok(ns)
    }
    fn wp(&self, name: &str) -> Result<Arg> {
        Ok(Arg::Ptr(self.w.ptr(name)?))
    }
    pub fn enable_profiling(&mut self) -> Result<()> {
        self.enable_profiling_n(4096)
    }
    /// Profiling with `n` timestamp events (one per launch between collections).
    pub fn enable_profiling_n(&mut self, n: u32) -> Result<()> {
        let pool = self.gpu.event_pool(n, true)?;
        // The events borrow the pool for the engine's lifetime; both live in the engine.
        let pool: ze::EventPool<'g> = unsafe { std::mem::transmute(pool) };
        self.prof_pool = Some(pool);
        let p: &ze::EventPool<'g> = unsafe { &*(self.prof_pool.as_ref().unwrap() as *const ze::EventPool<'g>) };
        self.prof_events = (0..n).map(|i| p.event(i)).collect::<ze::Result<_>>()?;
        self.reg = None; // re-record with the timestamp events
        Ok(())
    }

    fn launch(&self, name: &'static str, args: &[Arg], groups: u32, wg: u32) -> Result<()> {
        let k = &self.kern[name].k;
        k.set_group_size(wg, 1, 1)?;
        k.set_args(args)?;
        let ev = if let Some(e) = self.probe_event(name, args) {
            Some(e)
        } else if self.prof_events.is_empty() {
            None
        } else {
            let mut names = self.prof_names.borrow_mut();
            let e = &self.prof_events[names.len()];
            names.push(name);
            let mut u = args.iter().filter_map(|a| if let Arg::U32(v) = a { Some(*v) } else { None });
            self.prof_shapes.borrow_mut().push((u.next().unwrap_or(0), u.next().unwrap_or(0)));
            Some(e)
        };
        let target = if self.recording.get() { self.reg.as_ref().unwrap() } else { &self.list };
        target.launch(k, [groups, 1, 1], ev, &[])?;
        dbg_sync(target, self.recording.get(), name, args, groups)
    }

    /// MoE offload: adds this run's expert use counts to the heat file `path` (the T0 ranking of later runs).
    pub fn offload_save_heat(&self, path: Option<&std::path::Path>) -> Result<()> {
        self.off.as_ref().context("the MoE offload is off")?.save_heat(path)
    }

    /// MoE offload: loads T0 into what the GPU memory budget leaves after the engine's buffers (call after
    /// enable_prefill; otherwise the first step or prefill does), keeping room for the buffers allocated later: the
    /// prompt R / n of the layer-grouped prefill and, with `checkpoints`, the prefix checkpoint slots.
    pub fn offload_prepare(&self, checkpoints: bool) -> Result<()> {
        let Some(off) = self.off.as_ref() else { return Ok(()) };
        if off.prepared() {
            return Ok(());
        }
        let carry = self.prefill.as_ref().map_or(0, |p| self.max_ctx.min(prefill::grouped_cap()) * (p.bufs["R"].1 + p.bufs["n"].1));
        let slot = self.rec_state.iter().chain(&self.conv_state).flatten().map(|b| b.size / self.nseq).sum::<usize>() + self.ssz(&self.ple_hist);
        let ckpt = if checkpoints { cache::ckpt_slots() * slot } else { 0 };
        let kv: usize = self.kcache.iter().chain(&self.vcache).chain(&self.ikraw).chain(&self.ikc).flatten().map(|b| b.size).sum();
        eprintln!("offload: KV cache {:.2} GB for {} positions; reserved: prompt R/n {:.2} GB, prefix checkpoints {:.2} GB", kv as f64 / 1e9, self.max_ctx, carry as f64 / 1e9, ckpt as f64 / 1e9);
        if let Some(k) = self.kv.as_ref() {
            eprintln!("KV in CPU memory: {:.2} GB of host stores, {:.2} GB of GPU staging ({:.2} GB persistent; + the indexer keys above){}", k.store_bytes() as f64 / 1e9, (k.stage_bytes() + k.pers_bytes()) as f64 / 1e9, k.pers_bytes() as f64 / 1e9, if k.check { "; checking against the GPU cache" } else { "" });
        }
        off.prepare((carry + ckpt) as u64, self.mtp.is_some())
    }

    /// Layer `l` is an attention layer (index nl: the MTP layer).
    pub(crate) fn is_attn(&self, l: usize) -> bool {
        self.m.layers.get(l).map_or(l == self.m.layers.len(), |k| *k == LayerKind::Attn)
    }

    /// CPU KV: the handoff after layer `l`'s selection (replayed: barrier + signal, wait; eager: served now).
    pub(crate) fn kv_handoff(&self, l: usize, rows: Rows) -> Result<()> {
        let kv = self.kv.as_ref().unwrap();
        if self.recording.get() {
            self.x_ready(&kv.ready[l])?;
            Ok(self.target().wait_events(&[&kv.done[l]])?)
        } else {
            self.list.host_sync()?;
            self.kv_serve(l, rows)
        }
    }

    /// CPU KV: serves layer `l`'s handoff for `rows`.
    fn kv_serve(&self, l: usize, rows: Rows) -> Result<()> {
        let kv = self.kv.as_ref().unwrap();
        let site = match rows {
            Rows::Decode => crate::kvcpu::Site { m: 1, ctl: self.bufs["ctl"].ptr as *const u8, ctl_stride: 16, sel: self.bufs["sel"].ptr as *const u8, sel_stride: MAX_SEL * 4 },
            Rows::Chunk(m) => {
                let pf = self.prefill.as_ref().context("CPU KV handoff of chunk rows without prefill")?;
                let (c, cs) = (&pf.bufs["ctl"].0, pf.bufs["ctl"].1);
                let (s, ss) = (&pf.bufs["sel"].0, pf.bufs["sel"].1);
                crate::kvcpu::Site { m, ctl: c.ptr as *const u8, ctl_stride: cs, sel: s.ptr as *const u8, sel_stride: ss }
            }
        };
        let batch = self.batch_rows.borrow().clone();
        let seq = self.seq;
        let gpu_kv = match (&self.kcache.get(l), &self.vcache.get(l)) {
            (Some(Some(k)), Some(Some(v))) if kv.check => Some((k.ptr as *const u8, v.ptr as *const u8, k.size / self.nseq)),
            _ => None,
        };
        if self.kv_pers(rows) {
            return kv.serve_pers(l, site, seq, gpu_kv);
        }
        let seq_of = move |t: usize| batch.as_ref().map_or(seq, |b| b[t]);
        kv.serve(l, site, &seq_of, gpu_kv)
    }

    /// CPU KV: these rows go through the layer's persistent staging (decode, and verify rows of one slot).
    pub(crate) fn kv_pers(&self, rows: Rows) -> bool {
        match rows {
            Rows::Decode => true,
            Rows::Chunk(_) => self.verify_mode.get() && !self.in_batch(),
        }
    }

    /// CPU KV, eager chunk: layer `l`'s handoff for `m` chunk rows in groups that fit the staging area, `launch(t0, t1)`
    /// running each group's attention.
    pub(crate) fn kv_serve_groups(&self, l: usize, m: usize, launch: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<()> {
        let kv = self.kv.as_ref().unwrap();
        let pf = self.prefill.as_ref().context("CPU KV chunk handoff without prefill")?;
        let (c, cs) = (&pf.bufs["ctl"].0, pf.bufs["ctl"].1);
        let (s, ss) = (&pf.bufs["sel"].0, pf.bufs["sel"].1);
        let site = crate::kvcpu::Site { m, ctl: c.ptr as *const u8, ctl_stride: cs, sel: s.ptr as *const u8, sel_stride: ss };
        let batch = self.batch_rows.borrow().clone();
        let seq = self.seq;
        let seq_of = move |t: usize| batch.as_ref().map_or(seq, |b| b[t]);
        let gpu_kv = match (&self.kcache.get(l), &self.vcache.get(l)) {
            (Some(Some(k)), Some(Some(v))) if kv.check => Some((k.ptr as *const u8, v.ptr as *const u8, k.size / self.nseq)),
            _ => None,
        };
        kv.serve_groups(l, site, &seq_of, gpu_kv, launch)
    }

    /// The host side of a replayed list's handoffs over `layers`, in recorded order: per layer the CPU KV point (attention
    /// layers) then the expert point (MoE offload). On an error every remaining point is still released (the GPU must
    /// reach the fence) and the first error returned.
    pub(crate) fn serve_handoffs(&self, rows: Rows, layers: std::ops::Range<usize>) -> Result<()> {
        let mut err: Option<anyhow::Error> = None;
        let k = self.m.cfg.num_experts_per_tok as usize;
        for l in layers {
            if let Some(kv) = self.kv.as_ref().filter(|_| self.is_attn(l)) {
                if err.is_none() {
                    if let Err(e) = wait_event(&kv.ready[l], l).and_then(|_| self.kv_serve(l, rows)) {
                        err = Some(e);
                    }
                }
                kv.done[l].host_signal()?;
            }
            if let Some(off) = self.off.as_ref().filter(|o| l < o.nl) {
                if err.is_some() {
                    off.done[l].host_signal()?;
                    continue;
                }
                if let Err(e) = wait_event(&off.ready[l], l) {
                    err = Some(e);
                    off.done[l].host_signal()?;
                    continue;
                }
                // (these signal `done` themselves, also on an error)
                let r = match rows {
                    Rows::Decode => off.serve_layer(l, &self.bufs["ids"], &self.bufs["mixed"], k, self.bufs["wts"].ptr as *mut u8, &off.done[l]),
                    Rows::Chunk(m) => {
                        let pf = self.prefill.as_ref().unwrap();
                        let ((b, stride), (x, ldx), (w, ws)) = (&pf.bufs["ids"], &pf.bufs["mixed"], &pf.bufs["wts"]);
                        off.serve_rows_layer(l, b.ptr as *const u8, *stride, m, k, x.ptr as *const u8, *ldx, w.ptr as *mut u8, *ws, &off.done[l])
                    }
                };
                if let Err(e) = r {
                    err = Some(e);
                }
            }
        }
        err.map_or(Ok(()), Err)
    }

    /// Resets the handoff events (expert and CPU KV) after a list's fence.
    pub(crate) fn reset_handoff_events(&self) -> Result<()> {
        if let Some(o) = &self.off {
            o.reset_events()?;
        }
        if let Some(k) = &self.kv {
            k.reset_events()?;
        }
        Ok(())
    }

    /// MoE offload: the handle a monitor reads the published expert statistics from; None without the offload.
    pub fn offload_monitor(&self) -> Option<std::sync::Arc<std::sync::Mutex<crate::offload::Snapshot>>> {
        self.off.as_ref().map(|o| o.monitor())
    }

    /// CPU KV counters since the start: (rows copied into staging, rows written back, handoffs); None without it.
    pub fn kv_cpu_stats(&self) -> Option<(u64, u64, u64)> {
        self.kv.as_ref().map(|k| k.stats.get())
    }

    /// MoE offload counters since the start; None without it.
    pub fn offload_stats(&self) -> Option<crate::offload::Stats> {
        self.off.as_ref().map(|o| o.stats())
    }

    /// MoE offload: per layer the uses served from T0, T1, a prefetched slot, a read at the handoff.
    pub fn offload_layer_stats(&self) -> Option<Vec<[u64; 4]>> {
        self.off.as_ref().map(|o| o.layer_stats())
    }

    /// The BF16 embedding row of `token` when the embedding is in process memory.
    fn emb_row(&self, token: u32) -> Option<&[u8]> {
        let h2 = self.m.cfg.hidden_size as usize * 2;
        self.emb_cpu.as_ref().map(|e| &e[token as usize * h2..(token as usize + 1) * h2])
    }

    fn target(&self) -> &CmdList<'g> {
        if self.recording.get() { self.reg.as_ref().unwrap() } else { &self.list }
    }

    /// Enables the CPU+GPU split of the int8 head: the CPU computes the last `frac` of the rows with `threads`
    /// pinned workers (cores 1..=threads) plus the calling thread. Requires graph replay and the int8 head.
    pub fn enable_split(&mut self, frac: f64, threads: usize, gdn_frac: f64) -> Result<()> {
        anyhow::ensure!(self.replay && self.head_i8.is_some(), "the split needs graph replay and the int8 head");
        anyhow::ensure!(self.kv.is_none(), "the CPU split with the KV cache in CPU memory (Q4_KV_CPU=1) is not supported");
        anyhow::ensure!(self.w.q4a.is_empty(), "the CPU split computes BF16 rows: not available for OpenVINO int4 checkpoints");
        let v = self.m.cfg.vocab_size;
        let cpu_rows = ((v as f64 * frac) as u32 / 16) * 16;
        const MAX_EVENTS: u32 = 512;
        let evp = self.gpu.event_pool(MAX_EVENTS, false)?;
        let evp: ze::EventPool<'g> = unsafe { std::mem::transmute(evp) };
        let pr: &ze::EventPool<'g> = unsafe { &*(&evp as *const ze::EventPool<'g>) };
        let events = (0..MAX_EVENTS).map(|i| pr.event(i)).collect::<ze::Result<Vec<_>>>()?;
        self.split = Some(Split {
            pool: crate::cpu::Pool::new(threads, 1),
            _evp: evp,
            events,
            points: std::cell::RefCell::new(vec![]),
            // boundary on a 128-byte line of the bf16 logits (see gemv_split), and a multiple of 512 rows so the GPU's
            // argmax partials (one f32 / u32 per 16 rows) end on a 128-byte line: the CPU's candidate in the next slot
            // is on a line the GPU never writes (a shared line lost the CPU's store: no token >= the boundary, e.g.
            // <|im_end|>, could win in MTP verify)
            head_gpu_rows: (v - cpu_rows) / 512 * 512,
            gdn_frac,
            out_frac: std::env::var("Q4_SPLIT_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.4),
            moe_in_frac: std::env::var("Q4_SPLIT_MOE_IN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            moe_frac: std::env::var("Q4_SPLIT_MOE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            hc_frac: std::env::var("Q4_SPLIT_HC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.25),
            shared_cpu: std::env::var("Q4_SPLIT_SHARED").map_or(true, |v| v != "0"),
            sh_gu: vec![0; 2 * self.m.cfg.shared_expert_intermediate_size as usize],
            sh_hf: vec![0.0; self.m.cfg.shared_expert_intermediate_size as usize],
            xf: vec![0.0; 16384],
            stats: Default::default(),
        });
        crate::cpu::pin_current(0); // the caller orchestrates and computes too: P-core 0
        self.reg = None; // re-record with the split
        Ok(())
    }

    /// Signals a split point's x-ready event once every prior command has completed and its writes are visible
    /// to the host (barrier with a signal event; Q4_XREADY_SIGNAL=1: plain signal, for A/B).
    fn x_ready(&self, ev: &ze::Event<'g>) -> Result<()> {
        if std::env::var("Q4_XREADY_SIGNAL").is_ok_and(|v| v == "1") {
            Ok(self.target().signal(ev)?)
        } else {
            Ok(self.target().barrier(Some(ev), &[])?)
        }
    }

    /// Registers a split point while recording; returns its (x-ready, cpu-done) events.
    fn split_point(&self, job: PointJob) -> (&ze::Event<'g>, &ze::Event<'g>) {
        let sp = self.split.as_ref().unwrap();
        let mut pts = sp.points.borrow_mut();
        let i = pts.len();
        assert!(2 * i + 1 < sp.events.len(), "split: more than {} points", sp.events.len() / 2);
        pts.push(job);
        (&sp.events[2 * i], &sp.events[2 * i + 1])
    }

    /// A BF16 GEMV over n rows whose last `frac` rows the CPU computes (when the split is on): GPU rows
    /// [0, n_gpu) with the usual kernel, then wait for the CPU rows.
    fn gemv_split(&self, w: *const std::ffi::c_void, x: &'static str, y: &'static str, n: u32, k: u32, frac: f64) -> Result<()> {
        let cpu = ((n as f64 * frac) as u32 / 16) * 16;
        if self.split.is_none() || cpu == 0 {
            return self.gemv(Arg::Ptr(w), self.p(x), self.p(y), n, k);
        }
        // the GPU/CPU row boundary on a 128-byte line (64 bf16 rows): a GPU write of a shared line could write back
        // stale bytes over the CPU's rows
        let n_gpu = (n - cpu) / 64 * 64;
        let (ex, ec) = self.split_point(PointJob::Bf16 { w: w as *const u16, x, out: y, k: k as usize, r0: n_gpu as usize, r1: n as usize });
        self.x_ready(ex)?;
        self.gemv(Arg::Ptr(w), self.p(x), self.p(y), n_gpu, k)?;
        Ok(self.target().wait_events(&[ec])?)
    }

    /// The CPU part of the step: waits for the GPU's signal that x is ready, computes the tail rows of the head
    /// and its argmax candidate, and releases the GPU.
    fn split_cpu(&mut self) -> Result<()> {
        let points = self.split.as_ref().unwrap().points.borrow().clone();
        for (i, job) in points.iter().enumerate() {
            match job {
                PointJob::Head => self.split_head(i)?,
                PointJob::Offload { l } => {
                    let sp = self.split.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    while !sp.events[2 * i].is_signalled() {
                        if t0.elapsed().as_secs() >= 30 {
                            anyhow::bail!("offload: layer {l} router never signalled (GPU hang or device lost)");
                        }
                        std::hint::spin_loop();
                    }
                    let t1 = std::time::Instant::now();
                    let k = self.m.cfg.num_experts_per_tok as usize;
                    self.off.as_ref().unwrap().serve_layer(*l, &self.bufs["ids"], &self.bufs["mixed"], k, self.bufs["wts"].ptr as *mut u8, &sp.events[2 * i + 1])?;
                    let e = sp.stats.entry("offload").or_insert((0, 0.0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += (t1 - t0).as_secs_f64();
                    e.2 += t1.elapsed().as_secs_f64();
                }
                PointJob::Bf16 { w, x, out, k, r0, r1 } => {
                    let sp = self.split.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    while !sp.events[2 * i].is_signalled() {
                        std::hint::spin_loop();
                    }
                    let t1 = std::time::Instant::now();
                    let xs = self.bufs[x].as_slice::<u16>();
                    for (d, &b) in sp.xf[..*k].iter_mut().zip(&xs[..*k]) {
                        *d = f32::from_bits((b as u32) << 16);
                    }
                    let job = crate::cpu::Job::Bf16 { w: *w, x: sp.xf.as_ptr(), out: self.bufs[out].ptr as *mut u16, k: *k };
                    sp.pool.run(job, *r0, *r1, 16);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst); // CPU stores visible before the GPU proceeds
                    sp.events[2 * i + 1].host_signal()?;
                    let e = sp.stats.entry("bf16_rows").or_insert((0, 0.0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += (t1 - t0).as_secs_f64();
                    e.2 += t1.elapsed().as_secs_f64();
                    e.3 += ((r1 - r0) * k * 2) as f64;
                }
                PointJob::Shared { wgu, wdn } => {
                    let (h, si) = (self.m.cfg.hidden_size as usize, self.m.cfg.shared_expert_intermediate_size as usize);
                    let sp = self.split.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    while !sp.events[2 * i].is_signalled() {
                        std::hint::spin_loop();
                    }
                    let t1 = std::time::Instant::now();
                    let xs = self.bufs["mixed"].as_slice::<u16>();
                    for (d, &b) in sp.xf[..h].iter_mut().zip(&xs[..h]) {
                        *d = f32::from_bits((b as u32) << 16);
                    }
                    sp.pool.run(crate::cpu::Job::Bf16 { w: *wgu, x: sp.xf.as_ptr(), out: sp.sh_gu.as_mut_ptr(), k: h }, 0, 2 * si, 16);
                    let bf = |b: u16| f32::from_bits((b as u32) << 16);
                    let rbf = |f: f32| bf(crate::cpu::bf16_round(f));
                    for j in 0..si {
                        let g = bf(sp.sh_gu[j]);
                        sp.sh_hf[j] = rbf(rbf(g / (1.0 + (-g).exp())) * bf(sp.sh_gu[si + j]));
                    }
                    sp.pool.run(crate::cpu::Job::Bf16 { w: *wdn, x: sp.sh_hf.as_ptr(), out: self.bufs["sh_out"].ptr as *mut u16, k: si }, 0, h, 16);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst); // CPU stores visible before the GPU proceeds
                    sp.events[2 * i + 1].host_signal()?;
                    let e = sp.stats.entry("shared").or_insert((0, 0.0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += (t1 - t0).as_secs_f64();
                    e.2 += t1.elapsed().as_secs_f64();
                    e.3 += (3 * si * h * 2) as f64;
                }
                PointJob::MoeGu { l, lo } | PointJob::MoeDn { l, lo } => {
                    let gu = matches!(job, PointJob::MoeGu { .. });
                    let (h, mi, k) = (self.m.cfg.hidden_size as usize, self.m.cfg.moe_intermediate_size as usize, self.m.cfg.num_experts_per_tok as usize);
                    let sp = self.split.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    while !sp.events[2 * i].is_signalled() {
                        std::hint::spin_loop();
                    }
                    let t1 = std::time::Instant::now();
                    let mut ids = [0u32; 8];
                    ids[..k].copy_from_slice(&self.bufs["ids"].as_slice::<u32>()[..k]);
                    let x = self.w.experts[*l];
                    let (job, n, bytes) = if gu {
                        let xs = self.bufs["mixed"].as_slice::<u16>();
                        for (d, &b) in sp.xf[..h].iter_mut().zip(&xs[..h]) {
                            *d = f32::from_bits((b as u32) << 16);
                        }
                        let job = crate::cpu::Job::MoeGu { w: self.w.at(&x.gate_up) as *const u8, s: self.w.at(&x.gate_up_scale) as *const u8, ids, x: sp.xf.as_ptr(), hh: self.bufs["hh"].ptr as *mut u16, i: mi, k: h, lo: *lo };
                        (job, k * (mi - lo), k * (mi - lo) * 2 * (h + h / 32))
                    } else {
                        let hs = self.bufs["hh"].as_slice::<u16>();
                        for (d, &b) in sp.xf[..k * mi].iter_mut().zip(&hs[..k * mi]) {
                            *d = f32::from_bits((b as u32) << 16);
                        }
                        let mut wts = [0f32; 8];
                        for (d, &b) in wts.iter_mut().zip(&self.bufs["wts"].as_slice::<u16>()[..k]) {
                            *d = f32::from_bits((b as u32) << 16);
                        }
                        let job = crate::cpu::Job::MoeDn { w: self.w.at(&x.down) as *const u8, s: self.w.at(&x.down_scale) as *const u8, ids, wts, hh: sp.xf.as_ptr(), y: self.bufs["ydown"].ptr as *mut u16, h, i: mi, lo: *lo };
                        (job, k * (h - lo), k * (h - lo) * (mi + mi / 32))
                    };
                    sp.pool.run(job, 0, n, if gu { 4 } else { 16 });
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst); // CPU stores visible before the GPU proceeds
                    sp.events[2 * i + 1].host_signal()?;
                    let e = sp.stats.entry(if gu { "moe_gu" } else { "moe_dn" }).or_insert((0, 0.0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += (t1 - t0).as_secs_f64();
                    e.2 += t1.elapsed().as_secs_f64();
                    e.3 += bytes as f64;
                }
                PointJob::Sk { w, x, k, r0, r1, n, s } => {
                    let sp = self.split.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    while !sp.events[2 * i].is_signalled() {
                        std::hint::spin_loop();
                    }
                    let t1 = std::time::Instant::now();
                    let xs = self.bufs[x].as_slice::<u16>();
                    for (d, &b) in sp.xf[..*k].iter_mut().zip(&xs[..*k]) {
                        *d = f32::from_bits((b as u32) << 16);
                    }
                    let part = self.bufs["part"].ptr as *mut f32;
                    for j in 1..*s {
                        unsafe { std::ptr::write_bytes(part.add(j * n + r0), 0, r1 - r0) };
                    }
                    let job = crate::cpu::Job::Bf16F32 { w: *w, x: sp.xf.as_ptr(), out: part, k: *k };
                    sp.pool.run(job, *r0, *r1, 16);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst); // CPU stores visible before the GPU proceeds
                    sp.events[2 * i + 1].host_signal()?;
                    let e = sp.stats.entry("sk_rows").or_insert((0, 0.0, 0.0, 0.0));
                    e.0 += 1;
                    e.1 += (t1 - t0).as_secs_f64();
                    e.2 += t1.elapsed().as_secs_f64();
                    e.3 += ((r1 - r0) * k * 2) as f64;
                }
            }
        }
        Ok(())
    }

    fn split_head(&mut self, i: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (v, h) = (c.vocab_size as usize, c.hidden_size as usize);
        let sp = self.split.as_mut().unwrap();
        let t0 = std::time::Instant::now();
        while !sp.events[2 * i].is_signalled() {
            std::hint::spin_loop();
        }
        let t1 = std::time::Instant::now();
        let mixed = self.bufs["mixed"].as_slice::<u16>();
        for (d, &b) in sp.xf[..h].iter_mut().zip(&mixed[..h]) {
            *d = f32::from_bits((b as u32) << 16);
        }
        let hq = self.head_i8.as_ref().unwrap();
        let r0 = sp.head_gpu_rows as usize;
        let job = crate::cpu::Job::HeadI8 {
            q: hq.q.ptr as *const i8,
            scale: hq.scale.ptr as *const f32,
            x: sp.xf.as_ptr(),
            out: self.bufs["logits"].ptr as *mut u16,
            k: h,
            n_valid: tokenizer_first_unused() as usize,
        };
        let best = sp.pool.run(job, r0, v, 64);
        let ng = r0 / 16;
        unsafe {
            *(self.bufs["amax_v"].ptr as *mut f32).add(ng) = best.0;
            *(self.bufs["amax_i"].ptr as *mut u32).add(ng) = best.1;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst); // CPU stores visible before the GPU proceeds
                    sp.events[2 * i + 1].host_signal()?;
        let e = sp.stats.entry("head_i8").or_insert((0, 0.0, 0.0, 0.0));
        e.0 += 1;
        e.1 += (t1 - t0).as_secs_f64();
        e.2 += t1.elapsed().as_secs_f64();
        e.3 += ((v - r0) * h) as f64;
        Ok(())
    }

    /// Split statistics: per point kind (count, mean wait us, mean CPU us, CPU GB/s).
    pub fn split_stats(&self) -> Vec<(String, u64, f64, f64, f64)> {
        self.split.as_ref().map_or(vec![], |sp| {
            sp.stats.iter().map(|(k, (n, w, c, b))| (k.to_string(), *n, w / *n as f64 * 1e6, c / *n as f64 * 1e6, b / c / 1e9)).collect()
        })
    }
    pub fn reset_split_stats(&mut self) {
        if let Some(sp) = self.split.as_mut() {
            sp.stats.clear();
        }
    }

    fn host_phase(&self, name: &'static str, d: std::time::Duration) {
        let mut m = self.host_phases.borrow_mut();
        let e = m.entry(name).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += d.as_secs_f64() * 1e3;
    }

    fn collect_profile(&mut self) -> Result<()> {
        let names = if self.replay { self.rec_names.clone() } else { std::mem::take(&mut *self.prof_names.borrow_mut()) };
        let shapes = if self.replay { self.rec_shapes.clone() } else { std::mem::take(&mut *self.prof_shapes.borrow_mut()) };
        if std::env::var("Q4_TIMELINE").is_ok_and(|v| v == "1") && !names.is_empty() {
            let tick = self.gpu.info.timer_ns_per_tick;
            let ts: Vec<(u64, u64)> = (0..names.len()).map(|i| self.prof_events[i].kernel_ticks()).collect::<ze::Result<_>>()?;
            let (mut busy, mut first, mut last) = (0.0, u64::MAX, 0u64);
            for (i, &(a, b)) in ts.iter().enumerate() {
                busy += b.wrapping_sub(a) as f64 * tick;
                first = first.min(a);
                last = last.max(b);
                if i > 0 {
                    let gap = a.saturating_sub(ts[i - 1].1) as f64 * tick;
                    let e = self.timeline.entry((names[i - 1], names[i])).or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += gap;
                }
            }
            self.timeline_tot.0 += 1;
            self.timeline_tot.1 += last.saturating_sub(first) as f64 * tick;
            self.timeline_tot.2 += busy;
        }
        for (i, n) in names.iter().enumerate() {
            let ns = self.prof_events[i].kernel_ns()?;
            self.prof_events[i].host_reset()?;
            let e = self.prof.entry(n).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ns;
            let (a, b) = shapes.get(i).copied().unwrap_or((0, 0));
            let e = self.prof_shape.entry((n, a, b)).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ns;
        }
        Ok(())
    }
    fn gemv(&self, w: Arg, x: Arg, y: Arg, n: u32, k: u32) -> Result<()> {
        self.launch("gemv_bf16", &[w, x, y, Arg::U32(n), Arg::U32(k)], n.div_ceil(16), 256)
    }
    fn rmsnorm(&self, x: Arg, w: Arg, y: Arg, groups: u32, group: u32, shared: bool) -> Result<()> {
        let eps = self.m.cfg.rms_norm_eps as f32;
        self.launch("rmsnorm", &[x, w, y, Arg::U32(group), Arg::F32(eps), Arg::U32(shared as u32)], groups, 256)
    }

    /// One gated residual: n = hc_norm(R), mixed, inj (when `inject`).
    fn hc_pre(&self, prefix: &str, inject: bool) -> Result<()> {
        let c = &self.m.cfg;
        let (h, hc, lr) = (c.hidden_size, c.hc_count, c.hc_lowrank);
        // hc_norm in the prologue of the down || inject split-K GEMV (slice s = stream s = one norm group).
        let eps = c.rms_norm_eps as f32;
        let ninj = if inject { hc } else { 0 };
        let wraw = if inject { self.w.group(&format!("{prefix}.down_inject"))? } else { self.w.ptr(&format!("{prefix}.input_mix_weight_down.weight"))? };
        let w = Arg::Ptr(wraw);
        let nrows = lr + ninj;
        // n = hc_norm(R) was produced by the previous inject (or an explicit rmsnorm); plain split-K GEMV.
        let _ = eps;
        let hfrac = self.split.as_ref().map_or(0.0, |s| s.hc_frac);
        // slices: hc, or Q4_HC_SK when hc_up_mix_sk sums the partials (it takes the count)
        let sk = if self.upmix_sk && hfrac == 0.0 { self.hc_sk } else { hc };
        let stride = if self.upmix_sk && hfrac > 0.0 {
            self.gemv_sk_split(wraw, "n", nrows, hc * h, hc, hfrac)?
        } else {
            self.gemv_sk(w, self.p("n"), nrows, hc * h, sk)?;
            nrows
        };
        if self.upmix_sk {
            // hc_down_act_sk folded into the up/mix prologue
            return self.launch(
                self.bfk("hc_up_mix_sk", &format!("{prefix}.input_mix_weight_up.weight")),
                &[self.wp(&format!("{prefix}.input_mix_weight_up.weight"))?, self.p("part"), Arg::U32(sk), self.p("n"), self.p("mixed"), self.p("inj"), Arg::U32(h), Arg::U32(hc), Arg::U32(lr), Arg::U32(ninj), Arg::U32(stride), Arg::U32(self.upmix_cols)],
                h / self.upmix_cols,
                256,
            );
        }
        self.launch("hc_down_act_sk", &[self.p("part"), Arg::U32(hc), self.p("t"), self.p("inj_raw"), Arg::U32(lr), Arg::U32(ninj), Arg::F32(hc as f32)], (lr + ninj).div_ceil(256), 256)?;
        let inj_raw = if inject { self.p("inj_raw") } else { Arg::Ptr(std::ptr::null()) };
        // up projection fused with the mix: 16 columns x hc streams per work-group.
        self.launch(
            self.bfk("hc_up_mix", &format!("{prefix}.input_mix_weight_up.weight")),
            &[self.wp(&format!("{prefix}.input_mix_weight_up.weight"))?, self.p("t"), self.p("n"), self.p("mixed"), inj_raw, self.p("inj"), Arg::U32(h), Arg::U32(hc), Arg::U32(lr)],
            h / 16,
            256,
        )
    }
    /// Attention of one decode row over `sel`: attn_decode + attn_pv, or in Q4A builds the scores over 16 work-groups
    /// per kv head (attn_qk_part, hd 256 + attn_softmax) and P.V over 4 cell ranges (attn_pv_part + attn_pv_fin).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_row(&self, q: Arg, kc: Arg, vc: Arg, sel: Arg, gate: Arg, out: Arg, hd: u32, nkv: u32, nh: u32, scale: f32, ctl: Arg) -> Result<()> {
        if self.w.q4a.is_empty() || hd != 256 || nh / nkv > 8 {
            self.launch("attn_decode", &[q, kc, vc, sel, self.p("pscr"), gate, out, Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), ctl], nh, 256)?;
            return self.launch("attn_pv", &[vc, sel, self.p("pscr"), gate, out, Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), ctl], nh * hd / 64, 64);
        }
        self.launch("attn_qk_part", &[q, kc, vc, sel, self.p("pscr"), Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), ctl], nkv * 32, 256)?;
        self.launch("attn_softmax", &[self.p("pscr"), ctl], nh, 256)?;
        self.launch("attn_pv_part", &[vc, sel, self.p("pscr"), Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), ctl], nh * hd / 64 * 4, 64)?;
        self.launch("attn_pv_fin", &[self.p("pscr"), gate, out, Arg::U32(hd)], nh * hd / 256, 256)
    }

    /// Kernel `k`, or its BF16 build when `w` is a BF16 matrix of a Q4A checkpoint (the MTP mixer's up matrix:
    /// int8 in the OpenVINO export, dequantized at load).
    pub(crate) fn bfk(&self, k: &'static str, w: &str) -> &'static str {
        if self.w.q4a.is_empty() || self.w.q4a.contains(w) {
            return k;
        }
        match k {
            "hc_up_mix_sk" => "hc_up_mix_sk_bf",
            "hc_up_mix" => "hc_up_mix_bf",
            "hc_up_mix_sk_m" => "hc_up_mix_sk_m_bf",
            other => other,
        }
    }

    /// n = hc_norm(R) with the given block's weights (layer 0 and after the PLE update).
    fn hc_norm(&self, prefix: &str) -> Result<()> {
        let c = &self.m.cfg;
        self.rmsnorm(self.p("R"), self.wp(&format!("{prefix}.hc_norm.weight"))?, self.p("n"), c.hc_count, c.hidden_size, false)
    }
    /// R += o x inj (o: split-K partials if s > 0, else the bf16 vector `o`), then n = hc_norm_next(R) when given.
    fn inject_norm(&self, s: u32, o: &str, next: Option<&str>) -> Result<()> {
        let c = &self.m.cfg;
        let wnext = match next {
            Some(p) => self.wp(&format!("{p}.hc_norm.weight"))?,
            None => Arg::Ptr(std::ptr::null()),
        };
        // one work-group per stream (= norm group), 512 threads x 4 elements
        self.launch(
            "hc_inject_norm_ws",
            &[self.p("R"), self.p("part"), Arg::U32(s), self.p(o), self.p("inj"), wnext, self.p("n"), Arg::U32(c.hidden_size), Arg::F32(c.rms_norm_eps as f32)],
            c.hc_count,
            512,
        )
    }
    /// inject+norm whose input is the MoE combine (ydown, ids, sh_out, shared gate logit in moe_in[ne]).
    fn inject_norm_moe(&self, next: Option<&str>) -> Result<()> {
        let c = &self.m.cfg;
        let wnext = match next {
            Some(p) => self.wp(&format!("{p}.hc_norm.weight"))?,
            None => Arg::Ptr(std::ptr::null()),
        };
        self.launch(
            "hc_inject_norm_moe",
            &[self.p("R"), self.p("ydown"), self.p("ids"), self.p("sh_out"), self.ps("moe_in", c.num_experts), Arg::U32(c.num_experts_per_tok), self.p("inj"), wnext, self.p("n"),
              Arg::U32(c.hidden_size), Arg::F32(c.rms_norm_eps as f32)],
            c.hc_count,
            512,
        )
    }
    /// M-RoPE (t, h, w) position of sequence index `idx`: from the prompt's table, else text after it.
    pub(crate) fn rope_at(&self, idx: u32) -> [u32; 3] {
        Self::rope_of(&self.rope_tab, self.rope_end, idx)
    }
    /// M-RoPE position of index `idx` for a prompt table `tab` and the text position `end` after it.
    pub(crate) fn rope_of(tab: &[[u32; 3]], end: u32, idx: u32) -> [u32; 3] {
        match tab.get(idx as usize) {
            Some(p) => *p,
            None if tab.is_empty() => [idx; 3],
            None => [end + idx - tab.len() as u32; 3],
        }
    }

    fn cos_sin(&self, idx: u32) -> (Vec<u16>, Vec<u16>) {
        self.cos_sin3(self.rope_at(idx))
    }

    /// Interleaved M-RoPE rows (Qwen4MoeTextRotaryEmbedding.recomposition_frequencies): frequency i takes the h
    /// position when i % 3 == 1 and i < 3 * section[1], w when i % 3 == 2 and i < 3 * section[2], else t.
    fn cos_sin3(&self, p: [u32; 3]) -> (Vec<u16>, Vec<u16>) {
        let half = self.inv_freq.len();
        let sec = &self.m.cfg.rope_parameters.mrope_section;
        let (sh, sw) = (3 * sec.get(1).copied().unwrap_or(0) as usize, 3 * sec.get(2).copied().unwrap_or(0) as usize);
        let mut cs = vec![0u16; 2 * half];
        let mut sn = vec![0u16; 2 * half];
        for i in 0..half {
            let pos = if i % 3 == 1 && i < sh { p[1] } else if i % 3 == 2 && i < sw { p[2] } else { p[0] };
            let f = pos as f32 * self.inv_freq[i];
            let (c, s) = (bf16_bits(f.cos()), bf16_bits(f.sin()));
            cs[i] = c;
            cs[i + half] = c;
            sn[i] = s;
            sn[i + half] = s;
        }
        (cs, sn)
    }

    /// Row ids of the 16 n-gram heads for the current token (Qwen4MoeTextNGramEmbedding).
    fn ngram_rows(&self) -> [u64; 16] {
        self.ngram_rows_of(&self.history)
    }
    /// The PLE n-gram rows of the last token of `hist`.
    pub(crate) fn ngram_rows_of(&self, hist: &[u32]) -> [u64; 16] {
        let eos = 248044u32;
        let p = hist.len() - 1;
        // Position p is a segment start after any eos strictly before it; the sequence start acts likewise.
        let seg_start = hist[..p].iter().rposition(|&t| t == eos).map_or(0, |i| i + 1);
        let shifted = |s: usize| -> i64 { if p >= seg_start + s { hist[p - s] as i64 } else { eos as i64 } };
        let hpn = self.m.cfg.heads_per_ngram as usize;
        let mut rows = [0u64; 16];
        for ngram in 2..=self.m.cfg.ngram_size as usize {
            let mut mixed = shifted(0).wrapping_mul(self.ngram_mult[0]);
            for q in 1..ngram {
                mixed ^= shifted(q).wrapping_mul(self.ngram_mult[q]);
            }
            for j in 0..hpn {
                let hh = (ngram - 2) * hpn + j;
                rows[hh] = (mixed.rem_euclid(self.ngram_vocab[hh]) + self.ngram_off[hh]) as u64;
            }
        }
        rows
    }

    /// Runs one token at position `self.pos`; returns the argmax of the next-token logits.
    /// Grows the recorded lists' context bucket to cover position `last` (dropping the decode, MTP and verify lists
    /// so they are recorded again with the larger indexer grids).
    pub(crate) fn ensure_grid(&mut self, last: usize) {
        if last < self.grid_ctx.get() {
            return;
        }
        self.grid_ctx.set((last + 1).next_power_of_two().max(8192).min(self.max_ctx));
        self.reg = None;
        if let Some(m) = self.mtp.as_mut() {
            m.reg = None;
        }
        if let Some(p) = self.prefill.as_mut() {
            p.drop_verify_lists();
        }
    }

    pub fn step(&mut self, token: u32) -> Result<u32> {
        let tl_on = std::env::var("Q4_TIMELINE").is_ok_and(|v| v == "1");
        let mut tl_t = std::time::Instant::now();
        if tl_on {
            if let Some(last) = self.host_last.get() {
                self.host_phase("0 between steps", tl_t - last);
            }
        }
        let mut tl = |e: &Self, name: &'static str| {
            if tl_on {
                let now = std::time::Instant::now();
                e.host_phase(name, now - tl_t);
                tl_t = now;
            }
        };
        anyhow::ensure!((self.pos as usize) < self.max_ctx, "context full");
        self.offload_prepare(false)?;
        tl(self, "1a offload_prepare");
        self.ensure_grid(self.pos as usize);
        tl(self, "1b ensure_grid");
        self.history.push(token);
        let c = self.m.cfg.clone();
        let pos = self.pos;
        {
            let ctl = self.bufs.get_mut("ctl").unwrap().as_slice_mut::<u32>();
            ctl[0] = pos;
            ctl[1] = token;
            ctl[2] = pos;
        }
        let (cs, sn) = self.cos_sin(pos);
        self.bufs.get_mut("cs").unwrap().as_slice_mut::<u16>()[..cs.len()].copy_from_slice(&cs);
        self.bufs.get_mut("sn").unwrap().as_slice_mut::<u16>()[..sn.len()].copy_from_slice(&sn);
        let blk = pos + 1 - c.indexer_compress_ratio.min(pos + 1);
        let (csb, snb) = self.cos_sin(blk);
        self.bufs.get_mut("csb").unwrap().as_slice_mut::<u16>()[..csb.len()].copy_from_slice(&csb);
        self.bufs.get_mut("snb").unwrap().as_slice_mut::<u16>()[..snb.len()].copy_from_slice(&snb);
        tl(self, "1c ctl/rope");
        let rows = self.ngram_rows();
        self.bufs.get_mut("ple_rows").unwrap().as_slice_mut::<u64>()[..16].copy_from_slice(&rows);
        tl(self, "1d ngram_rows");
        if let Some(row) = self.emb_row(token) {
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), self.bufs["emb_stage"].ptr as *mut u8, row.len()) };
        }
        tl(self, "1e emb_row");
        let mut ple_jobs = vec![];
        if let Some(pm) = self.w.ple_map.as_ref() {
            let (d, s) = (self.bufs["ple_stage"].ptr as *mut u8, self.bufs["ple_stage_s"].ptr as *mut u8);
            ple_jobs = rows.iter().enumerate().map(|(h, &r)| (r, d as usize + h * pm.row_bytes, s as usize + h * pm.scale_bytes)).collect();
            if self.ple_ev.is_none() || !self.replay {
                // (eager: before the launches; the event, if any, is signalled at once)
                pm.copy_rows_ev(&ple_jobs, self.ple_ev.as_ref().map(|p| &p.0));
                ple_jobs.clear();
            }
            let ids: Vec<u64> = (0..16).collect();
            self.bufs.get_mut("ple_ids").unwrap().as_slice_mut::<u64>()[..16].copy_from_slice(&ids);
        }
        tl(self, "1f ple rows");
        if let Some(o) = self.off.as_ref() {
            o.begin_step(&[token], &[0, 1]);
        }

        if self.replay {
            if self.reg.is_none() {
                self.reg = Some(self.gpu.list(true)?);
                self.prof_names.borrow_mut().clear();
                if let Some(sp) = &self.split {
                    sp.points.borrow_mut().clear();
                }
                self.recording.set(true);
                let r = self.emit();
                self.recording.set(false);
                r?;
                self.reg.as_ref().unwrap().close()?;
                self.rec_names = std::mem::take(&mut *self.prof_names.borrow_mut());
                self.rec_shapes = std::mem::take(&mut *self.prof_shapes.borrow_mut());
            }
            tl(self, "1 before submit");
            self.gpu.submit(self.reg.as_ref().unwrap(), &self.fence)?;
            if let (Some(pm), Some((ev, _))) = (self.w.ple_map.as_ref(), self.ple_ev.as_ref()) {
                if !ple_jobs.is_empty() {
                    pm.copy_rows_ev(&ple_jobs, Some(ev));
                }
            }
            tl(self, "2 submit");
            if self.split.is_some() {
                self.split_cpu()?;
            }
            if self.split.is_none() {
                // (with the split the expert handoffs are split points)
                self.serve_handoffs(Rows::Decode, 0..self.m.layers.len())?;
            }
            tl(self, "3 handoffs");
            self.fence.wait().map_err(|e| anyhow::anyhow!("{e} (decode step, slot {}, pos {})", self.seq, self.pos))?;
            tl(self, "4 fence wait");
            self.fence.reset()?;
            self.reset_handoff_events()?;
            if let Some((ev, _)) = self.ple_ev.as_ref() {
                ev.host_reset()?;
            }
            tl(self, "5 resets");
            if let Some(sp) = &self.split {
                for e in &sp.events[..2 * sp.points.borrow().len()] {
                    e.host_reset()?;
                }
            }
        } else {
            self.emit()?;
            self.list.host_sync()?;
            if let Some((ev, _)) = self.ple_ev.as_ref() {
                ev.host_reset()?;
            }
        }
        if !self.prof_events.is_empty() {
            self.collect_profile()?;
        }
        tl(self, "6 after (profile, nan check)");
        if tl_on {
            self.host_last.set(Some(std::time::Instant::now()));
        }
        self.pos += 1;
        if let Ok(dir) = std::env::var("Q4_DUMP_HEAD") {
            // analysis aid: the head's input vector of every step
            use std::io::Write;
            let h = self.m.cfg.hidden_size as usize;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/mixed.bf16"))?;
            f.write_all(&self.bufs["mixed"].as_slice::<u8>()[..h * 2])?;
        }
        self.nan_check("decode step");
        Ok(self.bufs["amax"].as_slice::<u32>()[0])
    }

    /// All launches of one step, in transformers' order. Arguments do not depend on the position (it is in
    /// the control block), so the same launches serve every step when recorded once.
    fn emit(&self) -> Result<()> {
        let c = self.m.cfg.clone();
        let lm = "model.language_model";
        let (h, hc) = (c.hidden_size, c.hc_count);
        if self.emb_cpu.is_some() {
            // the row staged by step() (emb_ctl: token 0)
            self.launch("embed", &[self.p("emb_stage"), self.p("R"), Arg::U32(h), Arg::U32(hc), self.p("emb_ctl")], h.div_ceil(256), 256)?;
        } else {
            self.launch("embed", &[self.wp(&format!("{lm}.embed_tokens.weight"))?, self.p("R"), Arg::U32(h), Arg::U32(hc), self.p("ctl")], h.div_ceil(256), 256)?;
        }
        let rot = (c.head_dim as f64 * c.partial_rotary_factor) as u32;
        let eps = c.rms_norm_eps as f32;
        let nl = self.m.layers.len();
        for (l, kind) in self.m.layers.iter().enumerate() {
            let p = format!("{lm}.layers.{l}");
            if l as u32 == self.m.ple_layer {
                if let Some((ev, _)) = self.ple_ev.as_ref() {
                    // the rows staged by the host readers (signalled at once on the eager path)
                    self.target().wait_events(&[ev])?;
                }
                self.ple(&p)?;
            }
            if l == 0 || l as u32 == self.m.ple_layer {
                self.hc_norm(&format!("{p}.attn_hyper_connection"))?;
            }
            self.hc_pre(&format!("{p}.attn_hyper_connection"), true)?;
            match kind {
                LayerKind::Gdn => self.gdn(&p, l, eps)?,
                LayerKind::Attn => self.attn(&p, l, rot, eps)?,
            }
            // inject the mixer output, then the norm of the mlp gated residual.
            self.inject_norm(self.out_sk, "o", Some(&format!("{p}.mlp_hyper_connection")))?;
            self.hc_pre(&format!("{p}.mlp_hyper_connection"), true)?;
            self.moe(&p, l)?;
            // inject the MoE output, then the norm the next consumer of R needs (none before the PLE layer).
            let next = if l + 1 == nl {
                Some(format!("{lm}.hyper_connection_mixer"))
            } else if (l + 1) as u32 == self.m.ple_layer {
                None
            } else {
                Some(format!("{lm}.layers.{}.attn_hyper_connection", l + 1))
            };
            if self.combine_in_inject {
                self.inject_norm_moe(next.as_deref())?;
            } else {
                self.inject_norm(0, "moe_out", next.as_deref())?;
            }
        }
        self.hc_pre(&format!("{lm}.hyper_connection_mixer"), false)?;
        match &self.head_i8 {
            Some(hq) => {
                // With the split: signal x ready, the GPU computes rows [0, gpu_rows), waits for the CPU's rows
                // (and its argmax candidate in slot gpu_rows / 16).
                let gpu_rows = self.split.as_ref().map_or(c.vocab_size, |s| s.head_gpu_rows);
                let head_ev = self.split.as_ref().map(|_| self.split_point(PointJob::Head));
                if let Some((ex, _)) = head_ev {
                    self.x_ready(ex)?;
                }
                let ng = gpu_rows.div_ceil(16);
                let mut args = vec![Arg::Ptr(hq.q.ptr), Arg::Ptr(hq.scale.ptr), self.p("mixed"), self.p("logits"), Arg::U32(gpu_rows), Arg::U32(h), Arg::U32(tokenizer_first_unused()), self.p("amax_v"), self.p("amax_i")];
                if let Some(z) = &hq.zp {
                    args.push(Arg::Ptr(z.ptr));
                }
                self.launch("gemv_i8_head_amax", &args, ng, 256)?;
                let mut nres = ng;
                if let Some((_, ec)) = head_ev {
                    self.target().wait_events(&[ec])?;
                    nres += 1;
                }
                self.launch("argmax_final", &[self.p("amax_v"), self.p("amax_i"), Arg::U32(nres), self.p("amax")], 1, 1024)?;
            }
            None => self.gemv(self.wp("lm_head.weight")?, self.p("mixed"), self.p("logits"), c.vocab_size, h)?,
        }
        if self.head_i8.is_none() {
            self.launch("argmax", &[self.p("logits"), Arg::U32(tokenizer_first_unused()), self.p("ctl"), self.p("amax")], 1, 1024)?;
        }
        Ok(())
    }

    /// Logits of the last step as f32.
    /// Row `t`'s logits of the last batch step run with logits.
    pub fn batch_logits_row(&self, t: usize) -> Vec<f32> {
        let v = self.m.cfg.vocab_size as usize;
        self.bufs["blogits"].as_slice::<u16>()[t * v..(t + 1) * v].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }

    /// KV + indexer-key bytes per position of one sequence (attention layers and the MTP layer).
    pub fn kv_bytes_per_pos(m: &ModelDesc) -> usize {
        let c = &m.cfg;
        let attn = m.layers.iter().filter(|k| **k == LayerKind::Attn).count() + 1;
        attn * (2 * c.num_key_value_heads as usize * kv_row_bytes(c.head_dim as usize) + 128 * 2 + 128 * 2 / 4)
    }

    pub fn logits(&self) -> Vec<f32> {
        self.bufs["logits"].as_slice::<u16>().iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }

    fn gdn(&self, p: &str, l: usize, eps: f32) -> Result<()> {
        let c = &self.m.cfg;
        let a = format!("{p}.linear_attn");
        let h = c.hidden_size;
        let conv_ch = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
        let nv = c.linear_num_value_heads;
        // qkv || z || b || a in one GEMV over the row-concatenated group.
        let vd = nv * 128;
        let gfrac = self.split.as_ref().map_or(0.0, |s| s.gdn_frac);
        self.gemv_split(self.w.group(&format!("{p}.gdn_in"))?, "mixed", "gdn_in", conv_ch + vd + 2 * nv, h, gfrac)?;
        let (qkv, z, gb, ga) = (self.ps("gdn_in", 0), self.ps("gdn_in", conv_ch), self.ps("gdn_in", conv_ch + vd), self.ps("gdn_in", conv_ch + vd + nv));
        let cst = Arg::Ptr(self.sp(self.conv_state[l].as_ref().unwrap()));
        let rs = Arg::Ptr(self.sp(self.rec_state[l].as_ref().unwrap()));
        let _ = conv_ch;
        let v2 = std::env::var("Q4_GDN_V1").map_or(true, |v| v != "1");
        self.launch(
            if v2 { "gdn_conv_recur_v2" } else { "gdn_conv_recur" },
            &[qkv, cst, self.wp(&format!("{a}.conv1d.weight"))?, gb, ga, self.wp(&format!("{a}.A_log"))?, self.wp(&format!("{a}.dt_bias"))?, rs, self.p("core"),
              Arg::U32(c.linear_num_key_heads), Arg::U32(nv), self.p("ctl")],
            if v2 { nv * 4 } else { nv },
            128,
        )?;
        self.launch("gdn_gated_norm", &[self.p("core"), z, self.wp(&format!("{a}.norm.weight"))?, self.p("gated"), Arg::F32(eps)], nv, 128)?;
        let ofrac = self.split.as_ref().map_or(0.0, |s| s.out_frac);
        self.gemv_sk_split(self.w.ptr(&format!("{a}.out_proj.weight"))?, "gated", h, nv * 128, self.out_sk, ofrac)?;
        Ok(())
    }

    fn attn(&self, p: &str, l: usize, rot: u32, eps: f32) -> Result<()> {
        let c = &self.m.cfg;
        let a = format!("{p}.self_attn");
        let h = c.hidden_size;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (inh, ihd) = (c.indexer_n_heads, c.indexer_head_dim);
        // q(+gate) || k || v || indexer qk in one GEMV over the row-concatenated group.
        let (nq, nk) = (2 * nh * hd, nkv * hd);
        let afrac = self.split.as_ref().map_or(0.0, |s| s.gdn_frac);
        self.gemv_split(self.w.group(&format!("{p}.attn_in"))?, "mixed", "attn_in", nq + 2 * nk + (inh + c.indexer_kv_heads) * ihd, h, afrac)?;
        let (qg, kraw, vraw, idxqk) = (self.ps("attn_in", 0), self.ps("attn_in", nq), self.ps("attn_in", nq + nk), self.ps("attn_in", nq + 2 * nk));
        self.launch("attn_q_prep", &[qg, self.wp(&format!("{a}.q_norm.weight"))?, self.p("qout"), self.p("gate"), self.p("cs"), self.p("sn"), Arg::U32(hd), Arg::U32(rot), Arg::F32(eps)], nh, hd)?;
        let knw = self.wp(&format!("{a}.k_norm.weight"))?;
        if let Some(kv) = self.kv.as_ref() {
            // the new row to the layer's persistent staging row 0 (kvctl row 0: pos 0); the check mode also writes the
            // GPU cache
            let (pk, pv) = kv.pers_ptrs(l)?;
            self.launch("attn_kv_prep", &[kraw, vraw, knw, Arg::Ptr(pk), Arg::Ptr(pv), self.p("cs"), self.p("sn"), Arg::U32(hd), Arg::U32(rot), Arg::U32(nkv), Arg::F32(eps), Arg::Ptr(kv.kvctl.ptr)], nkv, hd)?;
        }
        if self.kcache[l].is_some() {
            let (kc, vc) = (Arg::Ptr(self.sp(self.kcache[l].as_ref().unwrap())), Arg::Ptr(self.sp(self.vcache[l].as_ref().unwrap())));
            self.launch("attn_kv_prep", &[kraw, vraw, knw, kc, vc, self.p("cs"), self.p("sn"), Arg::U32(hd), Arg::U32(rot), Arg::U32(nkv), Arg::F32(eps), self.p("ctl")], nkv, hd)?;
        }
        let (ikr, ikc) = (Arg::Ptr(self.sp(self.ikraw[l].as_ref().unwrap())), Arg::Ptr(self.sp(self.ikc[l].as_ref().unwrap())));
        let ikc2 = ikc;
        self.launch(
            "idx_prep",
            &[idxqk, self.wp(&format!("{a}.indexer.q_layernorm.weight"))?, self.wp(&format!("{a}.indexer.k_layernorm.weight"))?, self.p("iq"), ikr, ikc,
              self.p("cs"), self.p("sn"), self.p("csb"), self.p("snb"), Arg::U32(inh), Arg::U32(rot), Arg::U32(c.indexer_compress_ratio), Arg::F32(eps), self.p("ctl")],
            inh + 1,
            ihd,
        )?;
        let nb_max = (self.grid_ctx.get() as u32 / c.indexer_compress_ratio).div_ceil(16);
        self.launch("idx_score", &[self.p("iq"), ikc2, self.p("score"), Arg::U32(inh), Arg::U32(c.indexer_compress_ratio), self.p("ctl")], nb_max.max(1), 256)?;
        self.launch(idx_select_name(), &[self.p("score"), self.p("sel"), Arg::U32(c.indexer_compress_ratio), Arg::U32(c.indexer_budget), self.p("score_scr"), self.p("ctl")], 1, 256)?;
        let (kc, vc, sel) = match self.kv.as_ref() {
            Some(kv) => {
                // the selection's rows in the persistent staging, the selection remapped into sel2
                self.kv_handoff(l, Rows::Decode)?;
                let (pk, pv) = kv.pers_ptrs(l)?;
                (Arg::Ptr(pk), Arg::Ptr(pv), Arg::Ptr(kv.sel2.ptr))
            }
            None => (Arg::Ptr(self.sp(self.kcache[l].as_ref().unwrap())), Arg::Ptr(self.sp(self.vcache[l].as_ref().unwrap())), self.p("sel")),
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        self.attn_row(self.p("qout"), kc, vc, sel, self.p("gate"), self.p("attn"), hd, nkv, nh, scale, self.p("ctl"))?;
        let ofrac = self.split.as_ref().map_or(0.0, |s| s.out_frac);
        self.gemv_sk_split(self.w.ptr(&format!("{a}.o_proj.weight"))?, "attn", h, nh * hd, self.out_sk, ofrac)?;
        Ok(())
    }

    fn moe(&self, p: &str, l: usize) -> Result<()> {
        let c = &self.m.cfg;
        let mlp = format!("{p}.mlp");
        let h = c.hidden_size;
        let (ne, k, mi, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        // router || shared gate || shared gate_proj || shared up_proj in one GEMV over the group.
        let mfrac = self.split.as_ref().map_or(0.0, |s| s.moe_in_frac);
        let shared_cpu = self.split.as_ref().is_some_and(|s| s.shared_cpu);
        let sh_ev = if shared_cpu {
            // shared gate||up rows follow router + shared gate in the moe_in group
            let wgu = unsafe { (self.w.group(&format!("{p}.moe_in"))? as *const u16).add(((ne + 1) * h) as usize) };
            let wdn = self.w.ptr(&format!("{mlp}.shared_expert.down_proj.weight"))? as *const u16;
            let ev = self.split_point(PointJob::Shared { wgu, wdn });
            self.x_ready(ev.0)?;
            self.gemv(self.gp(&format!("{p}.moe_in"))?, self.p("mixed"), self.p("moe_in"), ne + 1, h)?;
            Some(ev)
        } else {
            self.gemv_split(self.w.group(&format!("{p}.moe_in"))?, "mixed", "moe_in", ne + 1 + 2 * si, h, mfrac)?;
            None
        };
        let (rlog, sg, shg, shu) = (self.ps("moe_in", 0), self.ps("moe_in", ne), self.ps("moe_in", ne + 1), self.ps("moe_in", ne + 1 + si));
        if ne == 256 && std::env::var("Q4_ROUTE_V3").is_ok_and(|v| v == "1") {
            self.launch("moe_route_v3", &[rlog, self.p("ids"), self.p("wts"), Arg::U32(ne), Arg::U32(k), self.p("nanf"), Arg::U32(l as u32)], 1, 16)?;
        } else {
            self.launch("moe_route_v2", &[rlog, self.p("ids"), self.p("wts"), Arg::U32(ne), Arg::U32(k), self.p("nanf"), Arg::U32(l as u32)], 1, ne)?;
        }
        let x = self.w.experts[l];
        let (gu, gus, dn, dns) = (Arg::Ptr(self.w.at(&x.gate_up)), Arg::Ptr(self.w.at(&x.gate_up_scale)), Arg::Ptr(self.w.at(&x.down)), Arg::Ptr(self.w.at(&x.down_scale)));
        if let Some(off) = self.off.as_ref().filter(|o| l < o.nl) {
            // MoE offload: the shared expert runs while the host makes the layer's experts resident (replayed: the
            // offload handoff; eager: synchronous), then the routed experts through the layer's expert table
            // with the CPU split the handoff is a split point (served in order by its host loop)
            anyhow::ensure!(!self.moe_v1, "Q4_MOE_V1 with the MoE offload");
            let hand = if !self.recording.get() {
                None
            } else if self.split.is_some() {
                Some(self.split_point(PointJob::Offload { l }))
            } else {
                Some((&off.ready[l], &off.done[l]))
            };
            if let Some((ex, _)) = hand {
                self.x_ready(ex)?;
            }
            if sh_ev.is_none() {
                self.launch("silu_mul", &[shg, shu, self.p("sh_h"), Arg::U32(si)], si.div_ceil(256), 256)?;
                self.gemv(self.wp(&format!("{mlp}.shared_expert.down_proj.weight"))?, self.p("sh_h"), self.p("sh_out"), h, si)?;
            }
            if let Some((_, ed)) = hand {
                self.target().wait_events(&[ed])?;
            } else {
                self.list.host_sync()?;
                off.ensure_all(l, self.bufs["ids"].as_slice::<u32>()[..k as usize].iter().copied())?;
            }
            let t = Arg::Ptr(off.table(l));
            const RPS: u32 = 4;
            self.launch("moe_gate_up_act_i4_t", &[t, t, self.p("ids"), self.p("mixed"), self.p("hh"), Arg::U32(mi), Arg::U32(h), Arg::U32(k), Arg::U32(mi)], (k * mi).div_ceil(16), 256)?;
            self.launch("moe_down_h_i4_t", &[t, t, self.p("ids"), self.p("hh"), self.p("wts"), self.p("ydown"), Arg::U32(h), Arg::U32(mi), Arg::U32(k), Arg::U32(RPS), Arg::U32(h)], (k * h / RPS).div_ceil(16), 256)?;
            if let Some((_, ec)) = sh_ev {
                self.target().wait_events(&[ec])?;
            }
            if self.combine_in_inject {
                return Ok(());
            }
            return self.launch("moe_combine", &[self.p("ydown"), self.p("ids"), self.p("sh_out"), sg, self.p("moe_out"), Arg::U32(h), Arg::U32(k)], h.div_ceil(256), 256);
        }
        if self.moe_v1 {
            self.launch("moe_gate_up", &[gu, gus, self.p("ids"), self.p("mixed"), self.p("gu"), Arg::U32(2 * mi), Arg::U32(h), Arg::U32(k)], (k * 2 * mi).div_ceil(16), 256)?;
            self.launch("moe_act", &[self.p("gu"), self.p("hh"), Arg::U32(mi), Arg::U32(k)], (k * mi).div_ceil(256), 256)?;
            self.launch("moe_down", &[dn, dns, self.p("ids"), self.p("hh"), self.p("wts"), self.p("ydown"), Arg::U32(h), Arg::U32(mi), Arg::U32(k)], (k * h).div_ceil(16), 256)?;
        } else {
            // SwiGLU in the gate_up epilogue (gate row r and up row r per sub-group), down reads h; 4 rows per
            // sub-group in down (P0 best).
            // With the split, the CPU computes the last rows of every selected expert (gate_up and down).
            const RPS: u32 = 4;
            // kernels of the layer's expert format (the CPU expert-row split exists for MXFP8 only)
            let (kgu, kdn) = match x.fmt {
                crate::weights::ExpertFmt::Mxfp8 => ("moe_gate_up_act", "moe_down_h"),
                crate::weights::ExpertFmt::Gptq4 { .. } => ("moe_gate_up_act_i4", "moe_down_h_i4"),
                crate::weights::ExpertFmt::Bf16 => ("moe_gate_up_act_bf", "moe_down_h_bf"),
            };
            let mf = if x.fmt == crate::weights::ExpertFmt::Mxfp8 { self.split.as_ref().map_or(0.0, |s| s.moe_frac) } else { 0.0 };
            let (ir, hr) = (mi - ((mi as f64 * mf) as u32 / 16) * 16, h - ((h as f64 * mf) as u32 / 16) * 16);
            let pt = |job: PointJob, on: bool| if on { Some(self.split_point(job)) } else { None };
            let p1 = pt(PointJob::MoeGu { l, lo: ir as usize }, ir < mi);
            if let Some((ex, _)) = p1 {
                self.x_ready(ex)?;
            }
            self.launch(kgu, &[gu, gus, self.p("ids"), self.p("mixed"), self.p("hh"), Arg::U32(mi), Arg::U32(h), Arg::U32(k), Arg::U32(ir)], (k * ir).div_ceil(16), 256)?;
            if let Some((_, ec)) = p1 {
                self.target().wait_events(&[ec])?;
            }
            let p2 = pt(PointJob::MoeDn { l, lo: hr as usize }, hr < h);
            if let Some((ex, _)) = p2 {
                self.x_ready(ex)?;
            }
            self.launch(kdn, &[dn, dns, self.p("ids"), self.p("hh"), self.p("wts"), self.p("ydown"), Arg::U32(h), Arg::U32(mi), Arg::U32(k), Arg::U32(RPS), Arg::U32(hr)], (k * hr / RPS).div_ceil(16), 256)?;
            if let Some((_, ec)) = p2 {
                self.target().wait_events(&[ec])?;
            }
        }
        if let Some((_, ec)) = sh_ev {
            self.target().wait_events(&[ec])?;
        } else {
            self.launch("silu_mul", &[shg, shu, self.p("sh_h"), Arg::U32(si)], si.div_ceil(256), 256)?;
            self.gemv(self.wp(&format!("{mlp}.shared_expert.down_proj.weight"))?, self.p("sh_h"), self.p("sh_out"), h, si)?;
        }
        if self.combine_in_inject {
            return Ok(()); // the following inject+norm combines (hc_inject_norm_moe)
        }
        self.launch("moe_combine", &[self.p("ydown"), self.p("ids"), self.p("sh_out"), sg, self.p("moe_out"), Arg::U32(h), Arg::U32(k)], h.div_ceil(256), 256)
    }

    fn ple(&self, p: &str) -> Result<()> {
        let c = &self.m.cfg;
        let q = format!("{p}.ple");
        let (h, hc, pe) = (c.hidden_size, c.hc_count, c.ple_embed_dim);
        let width = pe / 16;
        let gather = if self.w.ngram_i8 { "ple_gather_i8" } else if self.w.ngram_bf16 { "ple_gather_bf16" } else { "ple_gather" };
        let (tab, tsc, rows) = if self.w.ple_map.is_some() {
            (self.p("ple_stage"), self.p("ple_stage_s"), self.p("ple_ids"))
        } else {
            (Arg::Ptr(self.w.at(&self.w.ngram)), Arg::Ptr(self.w.at(&self.w.ngram_scale)), self.p("ple_rows"))
        };
        self.launch(gather, &[tab, tsc, rows, self.p("ple_emb"), Arg::U32(width)], pe.div_ceil(256), 256)?;
        self.gemv(self.wp(&format!("{q}.key_proj.weight"))?, self.p("ple_emb"), self.p("ple_key"), hc * h, pe)?;
        self.rmsnorm(self.p("ple_key"), self.wp(&format!("{q}.norm_key.weight"))?, self.p("ple_keyn"), hc, h, false)?;
        self.gemv(self.wp(&format!("{q}.value_proj.weight"))?, self.p("ple_emb"), self.p("ple_val"), h, pe)?;
        self.rmsnorm(self.p("R"), self.wp(&format!("{q}.norm_query.weight"))?, self.p("ple_qn"), hc, h, false)?;
        self.launch("ple_gate", &[self.p("ple_keyn"), self.p("ple_qn"), self.p("ple_val"), self.p("ple_gated"), Arg::U32(h)], hc, 256)?;
        self.rmsnorm(self.p("ple_gated"), self.wp(&format!("{q}.norm_conv.weight"))?, self.p("ple_normed"), hc, h, false)?;
        self.launch("ple_conv", &[self.p("ple_normed"), self.p("ple_gated"), Arg::Ptr(self.sp(&self.ple_hist)), self.wp(&format!("{q}.conv1d.weight"))?, self.p("R"), Arg::U32(hc * h)], (hc * h).div_ceil(256), 256)
    }

    pub fn gpu(&self) -> &Gpu {
        self.gpu
    }
}

impl<'g> Engine<'g> {
    /// NaN locator: reports (and clears) non-finite router inputs seen by the router kernels since the last check.
    pub(crate) fn nan_check(&mut self, what: &str) {
        let pos = self.pos;
        let f = self.bufs.get_mut("nanf").unwrap().as_slice_mut::<u32>();
        if f[0] != 0 {
            let tag = f[1].wrapping_sub(1);
            eprintln!("NAN: {what} at pos {pos}: {} non-finite router logits, first in layer {} row {}", f[0], tag & 0xff, tag >> 8);
            f[0] = 0;
            f[1] = 0;
        }
    }
}

impl<'g> Engine<'g> {
    /// The hang probe's event for an immediate-list launch (None when off or recording).
    pub(crate) fn probe_event(&self, name: &'static str, args: &[Arg]) -> Option<&ze::Event<'g>> {
        let (_, evs) = self.probe.as_ref()?;
        if self.recording.get() {
            return None;
        }
        let mut log = self.probe_log.borrow_mut();
        let i = log.len();
        if i >= evs.len() {
            return None;
        }
        let a: Vec<String> = args.iter().map(|a| match a {
            Arg::Ptr(p) => format!("{p:?}"),
            Arg::U32(v) => v.to_string(),
            Arg::U64(v) => v.to_string(),
            Arg::I32(v) => v.to_string(),
            Arg::F32(v) => v.to_string(),
        }).collect();
        log.push((name, a.join(", ")));
        Some(&evs[i])
    }

    /// host_sync of the immediate list; with the hang probe at most 60 s, then the first launch not finished is
    /// reported (with the launches before it) and the process aborts.
    pub(crate) fn sync_probe(&self, what: &str) -> Result<()> {
        let Some((_, evs)) = self.probe.as_ref() else {
            return Ok(self.list.host_sync()?);
        };
        if !self.list.host_sync_timeout(60_000_000_000)? {
            let log = self.probe_log.borrow();
            let first = (0..log.len()).find(|&i| !evs[i].is_signalled()).unwrap_or(log.len());
            eprintln!("HANG PROBE: {what}: launch {first} of {} has not finished after 60 s (seq {} pos {})", log.len(), self.seq, self.pos);
            for i in first.saturating_sub(6)..(first + 2).min(log.len()) {
                eprintln!("  #{i} {} {}: {}", if i < first { "done   " } else { "PENDING" }, log[i].0, log[i].1);
            }
            std::process::abort();
        }
        let mut log = self.probe_log.borrow_mut();
        for e in evs.iter().take(log.len()) {
            e.host_reset()?;
        }
        log.clear();
        Ok(())
    }
}

/// Hang hunting (Q4_DBG_SYNC=1): waits for every immediate-list launch (not while recording) and aborts with the
/// kernel's name and arguments if it has not finished within 20 s.
pub(crate) fn dbg_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q4_DBG_SYNC").is_ok_and(|v| v == "1"))
}

/// With Q4_DBG_SYNC=1 the MTP step runs eagerly too and a failing launch (page fault: device lost) is reported
/// with its name and arguments.
pub(crate) fn dbg_sync(list: &CmdList<'_>, recording: bool, name: &str, args: &[Arg], groups: u32) -> Result<()> {
    static NULLCHK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NULLCHK.get_or_init(|| std::env::var("Q4_DBG_NULL").is_ok_and(|v| v == "1")) {
        // pointer arguments below 1 MiB (null or null + offset), reported once per (kernel, argument)
        static SEEN: std::sync::Mutex<Vec<(String, usize)>> = std::sync::Mutex::new(Vec::new());
        for (i, a) in args.iter().enumerate() {
            if let Arg::Ptr(p) = a {
                if (*p as usize) < (1 << 20) {
                    let mut seen = SEEN.lock().unwrap();
                    if !seen.iter().any(|(n, j)| n == name && *j == i) {
                        seen.push((name.to_string(), i));
                        eprintln!("NULLARG: {name} arg {i} = {p:?} (recording {recording}, groups {groups})");
                    }
                }
            }
        }
    }
    if recording || !dbg_on() {
        return Ok(());
    }
    let r = list.host_sync_timeout(20_000_000_000);
    if !matches!(r, Ok(true)) {
        let a: Vec<String> = args.iter().map(|a| match a {
            Arg::Ptr(p) => format!("{p:?}"),
            Arg::U32(v) => v.to_string(),
            Arg::U64(v) => v.to_string(),
            Arg::I32(v) => v.to_string(),
            Arg::F32(v) => v.to_string(),
        }).collect();
        eprintln!("{}: {name} groups {groups} args [{}]", if r.is_ok() { "HANG" } else { "FAILED" }, a.join(", "));
        std::process::abort();
    }
    Ok(())
}

/// 8-bit KV cache (Q4_KV8=1, P7): Q8_0 cells as c0ven (fp16 scale per 32 values), for 1M-token contexts.
/// Q4_KV8=1 / 0; unset, on with the MoE offload (Q4_OFFLOAD=1: the Windows default, where the GPU
/// memory the KV takes comes out of T0; 14 prompts' outputs stay coherent, KV8 + MTP == KV8) and off otherwise.
pub fn kv8() -> bool {
    match std::env::var("Q4_KV8") {
        Ok(v) => v == "1",
        Err(_) => std::env::var("Q4_OFFLOAD").is_ok_and(|v| v == "1"),
    }
}

/// Positions of the indexer raw-key ring (IKRAW_RING of the _ring kernel modules).
pub(crate) const IKRAW_RING: usize = 4096;

/// The indexer's raw keys of an attention layer: max_ctx rows per slot, or with the KV cache in CPU memory a ring of
/// IKRAW_RING rows (host-readable: prefix checkpoints save the open block's).
pub(crate) fn ikraw_alloc<'g>(gpu: &'g Gpu, nseq: usize, max_ctx: usize) -> Result<Buf<'g>> {
    Ok(match kv_cpu_mode() {
        KvMode::Gpu => gpu.alloc(MemKind::Device, nseq * max_ctx * 128 * 2, 256)?,
        _ => gpu.alloc(MemKind::Shared, nseq * IKRAW_RING * 128 * 2, 256)?,
    })
}

/// Where the attention KV cache lives: GPU memory, CPU memory, or CPU memory checked against a kept GPU copy
/// (Q4_KV_CPU_CHECK=1). Q4_KV_CPU=1 / 0 forces CPU / GPU memory; else the first engine decides (CPU memory with the
/// MoE offload at 32K+ contexts, see Engine::new_seqs).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvMode {
    Gpu,
    Cpu,
    CpuCheck,
}

pub(crate) fn kv_cpu_mode() -> KvMode {
    KV_MODE.get().copied().unwrap_or_else(|| env_kv_mode(false))
}

static KV_MODE: std::sync::OnceLock<KvMode> = std::sync::OnceLock::new();

/// The KV mode from Q4_KV_CPU (1 / 0), else CPU memory when `auto_cpu`.
fn env_kv_mode(auto_cpu: bool) -> KvMode {
    let cpu = match std::env::var("Q4_KV_CPU").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => auto_cpu,
    };
    if !cpu {
        KvMode::Gpu
    } else if std::env::var("Q4_KV_CPU_CHECK").is_ok_and(|v| v == "1") {
        KvMode::CpuCheck
    } else {
        KvMode::Cpu
    }
}

/// The rows of a handoff: the decode buffers (one) or the chunk buffers (m: verify, batch, chunk).
#[derive(Clone, Copy)]
pub(crate) enum Rows {
    Decode,
    Chunk(usize),
}

/// Spins until the GPU signals `e` (layer `l`'s handoff), at most 30 s.
fn wait_event(e: &ze::Event<'_>, l: usize) -> Result<()> {
    let t = std::time::Instant::now();
    while !e.is_signalled() {
        if t.elapsed().as_secs() >= 30 {
            anyhow::bail!("layer {l}: the GPU never reached its handoff (hang or device lost)");
        }
        std::hint::spin_loop();
    }
    Ok(())
}

/// Bytes of one (position, KV head) row of `hd` values.
pub(crate) fn kv_row_bytes(hd: usize) -> usize {
    if kv8() { hd / 32 * 34 } else { hd * 2 }
}

/// Most prompt-lookup drafts per verify (Q4_LOOKUP_K, default 3; up to 7 on the <= 8 row verify kernels, but the
/// wider expert union of long verifies cost more than the extra accepted drafts on the prompts measured).
pub fn lookup_k() -> usize {
    std::env::var("Q4_LOOKUP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

/// Indexer selection kernel: v2 (radix select + bitonic sort, same result and order); Q4_IDXSEL_V1=1 restores
/// the repeated-maximum v1.

fn idx_select_name() -> &'static str {
    if std::env::var("Q4_IDXSEL_V1").is_ok_and(|v| v == "1") { "idx_select" } else { "idx_select_v2" }
}

fn tokenizer_endoftext() -> u32 {
    248_044
}

fn tokenizer_im_end() -> u32 {
    248_046
}

fn tokenizer_first_unused() -> u32 {
    248_077
}
