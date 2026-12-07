//! P4 prefill, milestone M1: the prompt in chunks of M tokens. Dense projections are M-row
//! GEMMs from the prefill module (each weight row read once per chunk, per-lane arithmetic identical to the
//! decode GEMVs); the sequential parts (HC mix/inject, GDN recurrence, attention + indexer, MoE routing/experts,
//! PLE) launch the decode kernels once per token with per-token control blocks and row pointers. Decode kernels,
//! the decode list and the decode buffers' layout are untouched; the state (KV, indexer keys, GDN, conv, PLE
//! history) is shared, so decode continues from a prefilled chunk directly. Without the CPU split the result is
//! bitwise equal to token-by-token decode.
use super::*;

/// Row strides (elements) of the chunk buffers; multiples of 64 so every row starts on a 128-byte line.
const PS: usize = 8192; // split-K partials per token: max S * N (4 * 2048)

pub struct Prefill<'g> {
    kern: std::collections::HashMap<&'static str, Kernel<'g>>,
    /// Dropped after its kernels.
    _module: Module<'g>,
    _module_xmx: Module<'g>,
    _module_gemm: Module<'g>,
    _module_moe: Module<'g>,
    _module_moe_xmx: Module<'g>,
    /// GEMM tile: (tokens per sub-group = 8 TM, rows per sub-group = 16 TN, sub-groups per work-group)
    gemm_tile: (u32, u32, u32),
    /// name -> (buffer, row stride in bytes)
    bufs: std::collections::HashMap<&'static str, (Buf<'g>, usize)>,
    pub m_max: usize,
    /// Verify (P8): rows whose state is snapshotted (M - 1 while verifying, else 0), and the snapshot buffers.
    nsnap: std::cell::Cell<u32>,
    snaps: Option<Snaps<'g>>,
    vsplit: Option<VSplit<'g>>,
    /// Recorded verify lists by row count, with their split points.
    vreg: Vec<Option<(CmdList<'g>, Vec<VJob>)>>,
    /// Small chunks (MTP catch-up): scalar M-row kernels instead of DPAS tiles.
    force_scalar: std::cell::Cell<bool>,
    /// The chunk being emitted has image-token rows (vrow).
    chunk_media: std::cell::Cell<bool>,
}

/// A CPU part of a verify chunk (rows [r0, r1) of a projection for the chunk's m activation rows).
#[derive(Clone, Copy)]
pub(crate) enum VJob {
    Bf16M { w: *const u16, x: *const u16, ldx: usize, out: *mut u16, ldo: usize, k: usize, r0: usize, r1: usize, m: usize },
    SkM { w: *const u16, x: *const u16, ldx: usize, part: *mut f32, ldp: usize, n: usize, s: usize, k: usize, r0: usize, r1: usize, m: usize },
    Head { x: *const u16, ldx: usize, k: usize, r0: usize, m: usize, bv: *mut f32, bi: *mut u32, ldb: usize, slot: usize },
    Shared { wgu: *const u16, wdn: *const u16, x: *const u16, ldx: usize, out: *mut u16, ldo: usize, m: usize },
}

/// CPU+GPU split of verify chunks (P8): GPU signals x-ready (event 2i), computes its rows, waits for the CPU
/// rows (event 2i+1); the host serves the points in order between emitting and syncing the chunk.
pub struct VSplit<'g> {
    _evp: ze::EventPool<'g>,
    events: Vec<ze::Event<'g>>,
    points: std::cell::RefCell<Vec<VJob>>,
    xf: Vec<f32>,
    sh_gu: Vec<u16>,
    sh_hf: Vec<f32>,
    scale: f64,
    /// per job kind: (count, wait-for-x s, cpu s)
    pub stats: std::collections::BTreeMap<&'static str, (u64, f64, f64)>,
}

/// Per-row state snapshots of a verify chunk (rows 0 .. kmax - 1): GDN states and conv windows per GDN layer, the
/// PLE ring, and the per-row argmax scratch.
pub struct Snaps<'g> {
    kmax: usize,
    gdn: Vec<Option<Buf<'g>>>,
    conv: Vec<Option<Buf<'g>>>,
    /// Deferred GDN state (Q4_GDN_DEFER): per layer the verify chunk's prep rows (qn, kn, v, beta/decay).
    gprep: Vec<Option<[Buf<'g>; 4]>>,
    ple: Buf<'g>,
    bv: Buf<'g>,
    bi: Buf<'g>,
    amax: Buf<'g>,
}

/// The scalar-accumulator variant of an M-row GEMM for <= 4 rows (verify chunks; Q4_GEMM_M4=0 off).
fn m4(m: usize, name: &'static str) -> &'static str {
    if m > 8 || std::env::var("Q4_GEMM_M4").is_ok_and(|v| v == "0") {
        return name;
    }
    match (name, m > 4) {
        ("gemm_bf16_m", false) => "gemm_bf16_m4",
        ("gemm_bf16_m", true) => "gemm_bf16_m8",
        (_, false) => "gemm_bf16_sk_m4",
        (_, true) => "gemm_bf16_sk_m8",
    }
}

/// GDN deferred state replay in verify (Q4_GDN_DEFER=0: per-row state snapshots instead).
fn gdn_defer() -> bool {
    std::env::var("Q4_GDN_DEFER").map_or(true, |v| v != "0")
}

impl<'g> Prefill<'g> {
    /// Drops the recorded verify lists (recorded again on their next use).
    pub(super) fn drop_verify_lists(&mut self) {
        self.vreg.iter_mut().for_each(|v| *v = None);
    }
    /// The recorded verify lists (they point at the current sequence slot's state), for parking with its slot.
    pub(super) fn take_verify_lists(&mut self) -> Vec<Option<(CmdList<'g>, Vec<VJob>)>> {
        self.vreg.iter_mut().map(|v| v.take()).collect()
    }
    pub(super) fn put_verify_lists(&mut self, v: Vec<Option<(CmdList<'g>, Vec<VJob>)>>) {
        if v.len() == self.vreg.len() {
            self.vreg = v;
        }
    }
}

fn pad64(x: usize) -> usize {
    x.div_ceil(64) * 64
}

impl<'g> Engine<'g> {
    /// Allocates the prefill module and chunk buffers for chunks of up to `m_max` tokens.
    pub fn enable_prefill(&mut self, m_max: usize) -> Result<()> {
        let gpu = self.gpu;
        let c = &self.m.cfg;
        let module = if kv8() { gpu.module(kernels::QWEN4_PREFILL_KV8, "qwen4_prefill_kv8")? } else { gpu.module(kernels::QWEN4_PREFILL, "qwen4_prefill")? };
        let module_xmx = if kv8() { gpu.module(kernels::QWEN4_PREFILL_XMX_KV8, "qwen4_prefill_xmx_kv8")? } else { gpu.module(kernels::QWEN4_PREFILL_XMX, "qwen4_prefill_xmx")? };
        // GEMM tile variant (tuning): "" = TM 8 / TN 2 / 4 sub-groups
        let (gbin, gemm_tile): (&[u8], (u32, u32, u32)) = match std::env::var("Q4_PF_GEMM").as_deref() {
            Ok("g8") => (kernels::QWEN4_PREFILL_XMX_G8, (64, 32, 8)),
            Ok("k32") => (kernels::QWEN4_PREFILL_XMX_K32, (64, 32, 4)),
            Ok("k32g8") => (kernels::QWEN4_PREFILL_XMX_K32G8, (64, 32, 8)),
            Ok("t44") => (kernels::QWEN4_PREFILL_XMX_T44, (32, 64, 4)),
            Ok("t161") => (kernels::QWEN4_PREFILL_XMX_T161, (128, 16, 4)),
            Ok("k32g16") => (kernels::QWEN4_PREFILL_XMX_K32G16, (64, 32, 16)),
            Ok("k32g8p4") => (kernels::QWEN4_PREFILL_XMX_K32G8P4, (64, 32, 8)),
            Ok("k32g8p1") => (kernels::QWEN4_PREFILL_XMX_K32G8P1, (64, 32, 8)),
            Ok("base") => (kernels::QWEN4_PREFILL_XMX, (64, 32, 4)),
            // timing experiments (wrong results)
            Ok("noa") => (kernels::QWEN4_PREFILL_XMX_NOA, (64, 32, 16)),
            Ok("nob") => (kernels::QWEN4_PREFILL_XMX_NOB, (64, 32, 16)),
            Ok("noab") => (kernels::QWEN4_PREFILL_XMX_NOAB, (64, 32, 16)),
            // default: 32 k per step with 2-step prefetch, 16 sub-groups per work-group (best measured)
            _ => (kernels::QWEN4_PREFILL_XMX_K32G16, (64, 32, 16)),
        };
        let module_gemm = gpu.module(gbin, "qwen4_prefill_gemm")?;
        // experts in the non-MXFP8 formats (int4 checkpoint): verify / chunk kernels
        let module_moe = gpu.module(kernels::QWEN4_MOE, "qwen4_moe")?;
        let module_moe_xmx = gpu.module(kernels::QWEN4_MOE_XMX, "qwen4_moe_xmx")?;
        const XMX: &[&str] = &["gemm_dpas_bf16", "gemm_dpas_sk", "moe_gate_up_dpas", "moe_down_dpas", "attn_prefill_dpas", "moe_gate_up_dpas3", "moe_down_dpas3"];
        let mut kern = std::collections::HashMap::new();
        for n in ["gemm_bf16_m", "gemm_bf16_sk_m", "gemm_bf16_m4", "gemm_bf16_sk_m4", "gemm_bf16_m8", "gemm_bf16_sk_m8", "moe_gate_up_g8", "moe_down_g8", "moe_group_act", "moe_gate_up_g4", "moe_down_g4", "hc_up_mix_sk_m", "moe_group", "moe_gate_up_g", "moe_down_g", "embed_m", "attn_decode_m", "attn_pv_m",
                  "gdn_conv_recur_v2_m", "gdn_gated_norm_m", "hc_inject_norm_ws_m", "hc_inject_norm_moe_m", "moe_route_v2_m", "silu_mul_m", "gemm_dpas_bf16", "gemm_dpas_sk", "attn_q_prep_m", "attn_kv_prep_m",
                  "idx_prep_m", "idx_compress_m", "idx_score_m", "idx_score_dpas_m", "idx_select_v2_m", "hc_down_act_m", "hc_mix_m", "moe_tiles", "moe_scatter_m", "moe_gate_up_dpas",
                  "moe_down_dpas", "ple_gather_m", "rmsnorm_m", "ple_gate_m", "ple_conv_m", "ple_hist_m", "attn_prefill_dpas", "gdn_prep_m", "gdn_scan_m", "gdn_conv_state_m", "gemm2_dpas_bf16", "gemm2_dpas_sk", "moe_group_par", "moe_group_cnt", "moe_group_off", "moe_group_put", "part_sum_m", "moe_combine_m", "hc_inject_o_m", "gemm3_dpas_bf16", "gemm3_dpas_sk", "moe_gate_up_dpas3", "moe_down_dpas3", "head_i8_amax_m", "gdn_conv_snap_m", "gdn_conv_snap_state_m", "gdn_scan_state_m", "gdn_scan_out_m", "gdn_scan_snap_m",
                  "ple_snap_m", "mtp_embed_m", "mtp_combine_m", "embed_media_m"] {
            let km = if n.starts_with("gemm_dpas") || n.starts_with("gemm2_dpas") || n.starts_with("gemm3_dpas") { &module_gemm } else if XMX.contains(&n) { &module_xmx } else { &module };
            kern.insert(n, km.kernel(n)?);
        }
        for n in ["moe_gate_up_g4_i4", "moe_down_g4_i4", "moe_gate_up_g8_i4", "moe_down_g8_i4", "moe_gate_up_g4_bf", "moe_down_g4_bf",
                  "moe_gate_up_g8_bf", "moe_down_g8_bf", "ple_gather_m_bf16", "moe_act_f32"] {
            kern.insert(n, module_moe.kernel(n)?);
        }
        for n in ["moe_gu_dpas_i4", "moe_down_dpas_i4", "moe_gate_up_dpas_bf", "moe_down_dpas_bf"] {
            kern.insert(n, module_moe_xmx.kernel(n)?);
        }
        let (h, hc) = (c.hidden_size as usize, c.hc_count as usize);
        let conv_ch = (2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim) as usize;
        let nv = c.linear_num_value_heads as usize;
        let vd = nv * 128;
        let (nh, nkv, hd) = (c.num_attention_heads as usize, c.num_key_value_heads as usize, c.head_dim as usize);
        let attn_in = 2 * nh * hd + 2 * nkv * hd + ((c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim) as usize;
        let (ne, si) = (c.num_experts as usize, c.shared_expert_intermediate_size as usize);
        let (k, mi) = (c.num_experts_per_tok as usize, c.moe_intermediate_size as usize);
        let rows: &[(&'static str, usize)] = &[
            ("ctl", 16),
            ("cs", 128),
            ("sn", 128),
            ("csb", 128),
            ("snb", 128),
            ("ple_rows", 128),
            // mapped PLE table: each row's 16 table rows staged (row t at t * 16 + h), ids t * 16 + h
            ("ple_stage", self.w.ple_map.as_ref().map_or(64, |pm| 16 * pm.row_bytes)),
            ("ple_stage_s", self.w.ple_map.as_ref().map_or(64, |pm| (16 * pm.scale_bytes).max(64))),
            ("ple_ids", 128),
            ("R", hc * h * 2),
            ("n", hc * h * 2),
            ("mixed", h * 2),
            ("inj", 128),
            ("part", PS * 4),
            ("gdn_in", pad64(conv_ch + vd + 2 * nv) * 2),
            ("core", vd * 2),
            ("gated", vd * 2),
            ("attn_in", pad64(attn_in) * 2),
            ("attn", nh * hd * 2),
            ("moe_in", pad64(ne + 1 + 2 * si) * 2),
            ("sh_h", pad64(si) * 2),
            ("sh_out", h * 2),
            // grouped MoE: per token k pairs (pair = token * k + slot)
            ("ids", k * 4),
            ("wts", k * 2),
            ("hh", k * mi * 2),
            ("y", k * h * 2),
            ("eoff", (ne + 1) * 4),
            ("qout", nh * hd * 2),
            ("gate", nh * hd * 2),
            ("sel", MAX_SEL * 4),
            ("pscr", nh * 4096 * 4),
            ("t", c.hc_lowrank as usize * 2),
            // MTP over a chunk
            ("mtp_ids", 64),
            // image-token rows: row of the media embeddings or u32::MAX
            ("vrow", 4),
            ("mtp_e", h * 2),
            ("mtp_en", h * 2),
            ("mtp_E", h * 2),
            ("mtp_Rn", hc * h * 2),
            ("mtp_Y", hc * h * 2),
            ("o", h * 2),
            // GDN v3 (exact strides: the kernels index per token directly)
            ("gqn", c.linear_num_key_heads as usize * 128 * 4),
            ("gkn", c.linear_num_key_heads as usize * 128 * 4),
            ("gv", nv * 128 * 4),
            ("gbd", nv * 2 * 4),
            // PLE layer
            ("ple_emb", c.ple_embed_dim as usize * 2),
            ("ple_key", hc * h * 2),
            ("ple_keyn", hc * h * 2),
            ("ple_val", h * 2),
            ("ple_qn", hc * h * 2),
            ("ple_gated", hc * h * 2),
            ("ple_normed", hc * h * 2),
            // DPAS experts: tile table (bound m k / 64 + ne), activation rows and h in sorted pair order
            ("tiles", 16 * (k + ne)),
            ("ntiles", 64),
            ("xs", k * h * 2),
            ("hs", k * mi * 2),
            // int4 DPAS gate||up rows in fp32 (pairs in sorted order)
            ("guf", k * 2 * mi * 4),
            ("u", hc * h * 2),
            ("iq", (c.indexer_n_heads * c.indexer_head_dim) as usize * 2),
            ("score", (self.max_ctx / c.indexer_compress_ratio as usize + 64) * 4),
            ("elist", (k + ne) * 4),
            // parallel grouping: per-block (256 pairs) expert counts / first slots
            ("gcnt", ne * 4),
        ];
        let mut bufs = std::collections::HashMap::new();
        for &(name, stride) in rows {
            let b = gpu.alloc(MemKind::Shared, stride * m_max, 256)?;
            bufs.insert(name, (b, stride));
        }
        let kern: std::collections::HashMap<&'static str, Kernel<'g>> = unsafe { std::mem::transmute(kern) };
        let module: Module<'g> = unsafe { std::mem::transmute(module) };
        let module_xmx: Module<'g> = unsafe { std::mem::transmute(module_xmx) };
        let module_gemm: Module<'g> = unsafe { std::mem::transmute(module_gemm) };
        let module_moe: Module<'g> = unsafe { std::mem::transmute(module_moe) };
        let module_moe_xmx: Module<'g> = unsafe { std::mem::transmute(module_moe_xmx) };
        let bufs: std::collections::HashMap<&'static str, (Buf<'g>, usize)> = unsafe { std::mem::transmute(bufs) };
        self.prefill = Some(Prefill { kern, _module: module, _module_xmx: module_xmx, _module_gemm: module_gemm, _module_moe: module_moe, _module_moe_xmx: module_moe_xmx, gemm_tile, bufs, m_max, nsnap: std::cell::Cell::new(0), snaps: None, vsplit: None, vreg: (0..9).map(|_| None).collect(), force_scalar: std::cell::Cell::new(false), chunk_media: std::cell::Cell::new(false) });
        Ok(())
    }

    /// Batched per-token kernels (M4a); Q4_PF_TOKWISE=1 launches the decode kernels per token (M1 path).
    fn batched(&self) -> bool {
        std::env::var("Q4_PF_TOKWISE").map_or(true, |v| v != "1")
    }
    /// Row stride of chunk buffer `name` in elements of `esize` bytes.
    fn ld(&self, name: &str, esize: usize) -> u32 {
        (self.prefill.as_ref().unwrap().bufs[name].1 / esize) as u32
    }

    /// Row `t` of chunk buffer `name`, offset by `elems` elements of `esize` bytes.
    fn pr(&self, name: &str, t: usize, elems: usize, esize: usize) -> Arg {
        let (b, stride) = &self.prefill.as_ref().unwrap().bufs[name];
        Arg::Ptr(unsafe { (b.ptr as *const u8).add(t * stride + elems * esize) } as *const std::ffi::c_void)
    }
    fn pr16(&self, name: &str, t: usize) -> Arg {
        self.pr(name, t, 0, 2)
    }
    fn plaunch(&self, name: &'static str, args: &[Arg], groups: u32, wg: u32) -> Result<()> {
        let k = &self.prefill.as_ref().unwrap().kern[name];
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
            Some(e)
        };
        self.target().launch(k, [groups, 1, 1], ev, &[])?;
        crate::engine::dbg_sync(self.target(), self.recording.get(), name, args, groups)
    }

    /// Adds the timestamps of the launches since the last call to `prof` (prefill runs on the immediate list).
    fn collect_prefill_profile(&mut self) -> Result<()> {
        let names = std::mem::take(&mut *self.prof_names.borrow_mut());
        for (i, n) in names.iter().enumerate() {
            let ns = self.prof_events[i].kernel_ns()?;
            self.prof_events[i].host_reset()?;
            let e = self.prof.entry(n).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ns;
        }
        Ok(())
    }
    /// DPAS GEMMs (M3); Q4_PF_DPAS=0 keeps the scalar GEMMs that are bitwise equal to decode.
    fn dpas(&self) -> bool {
        // verify chunks (2..4 rows) are bandwidth-bound: the scalar M-row kernels (bitwise = decode) are faster
        // than DPAS tiles of 64-256 tokens, and keep speculative output identical to plain decoding
        !self.verify_mode.get()
            && !self.prefill.as_ref().is_some_and(|p| p.force_scalar.get())
            && std::env::var("Q4_PF_DPAS").map_or(true, |v| v != "0")
    }
    /// The 256 x 256 work-group GEMM for the bf16-out GEMMs (default; Q4_PF_GEMM2=0 off). The split-K GEMMs
    /// keep the 16-sub-group tile (faster there).
    fn gemm2(&self) -> bool {
        std::env::var("Q4_PF_GEMM2").map_or(true, |v| v != "0")
    }

    /// DPAS GEMM grid for the selected tile: (work-groups, work-group size).
    fn dpas_grid(&self, n: u32, m: usize) -> (u32, u32) {
        let (tt, tn, gsg) = self.prefill.as_ref().unwrap().gemm_tile;
        (n.div_ceil(tn * gsg) * (m as u32).div_ceil(tt), 16 * gsg)
    }

    /// Y[m] = W X[m] for the chunk's rows (bf16 out, row strides in elements).
    fn gemm(&self, w: Arg, x: &str, y: &str, n: u32, k: u32, m: usize) -> Result<()> {
        let pf = self.prefill.as_ref().unwrap();
        let (ldx, ldy) = (pf.bufs[x].1 / 2, pf.bufs[y].1 / 2);
        self.gemm_ld(w, x, ldx, y, ldy, n, k, m)
    }
    /// gemm with explicit row strides (elements), e.g. a [M][hc][H] buffer as M*hc rows of H.
    #[allow(clippy::too_many_arguments)]
    fn gemm_ld(&self, w: Arg, x: &str, ldx: usize, y: &str, ldy: usize, n: u32, k: u32, m: usize) -> Result<()> {
        if self.dpas() && std::env::var("Q4_PF_GEMM3").map_or(true, |v| v != "0") {
            return self.plaunch(
                "gemm3_dpas_bf16",
                &[w, Arg::U32(n), Arg::U32(k), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr16(y, 0), Arg::U32(ldy as u32)],
                n.div_ceil(256) * (m as u32).div_ceil(256),
                512,
            );
        }
        if self.dpas() && self.gemm2() {
            return self.plaunch(
                "gemm2_dpas_bf16",
                &[w, Arg::U32(n), Arg::U32(k), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr16(y, 0), Arg::U32(ldy as u32)],
                n.div_ceil(256) * (m as u32).div_ceil(256),
                512,
            );
        }
        if self.dpas() {
            return self.plaunch(
                "gemm_dpas_bf16",
                &[w, Arg::U32(n), Arg::U32(k), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr16(y, 0), Arg::U32(ldy as u32)],
                self.dpas_grid(n, m).0,
                self.dpas_grid(n, m).1,
            );
        }
        self.plaunch(m4(m, "gemm_bf16_m"), &[w, self.pr16(x, 0), self.pr16(y, 0), Arg::U32(n), Arg::U32(k), Arg::U32(m as u32), Arg::U32(ldx as u32), Arg::U32(ldy as u32)], n.div_ceil(16), 256)
    }
    /// gemm with the verify split: CPU rows [n_gpu, n) (row-major weight at `w`).
    fn gemm_vs(&self, w: *const std::ffi::c_void, x: &str, y: &str, n: u32, k: u32, m: usize, frac: f64) -> Result<()> {
        if !self.vsplit_on() {
            return self.gemm(Arg::Ptr(w), x, y, n, k, m);
        }
        let n_gpu = self.vsplit_rows(n, frac);
        if n_gpu == n {
            return self.gemm(Arg::Ptr(w), x, y, n, k, m);
        }
        let pf = self.prefill.as_ref().unwrap();
        let (ldx, ldy) = (pf.bufs[x].1 / 2, pf.bufs[y].1 / 2);
        let job = VJob::Bf16M { w: w as *const u16, x: pf.bufs[x].0.ptr as *const u16, ldx, out: pf.bufs[y].0.ptr as *mut u16, ldo: ldy, k: k as usize, r0: n_gpu as usize, r1: n as usize, m };
        let (ex, ec) = self.vpoint(job).unwrap();
        self.x_ready(ex)?;
        self.gemm(Arg::Ptr(w), x, y, n_gpu, k, m)?;
        Ok(self.target().wait_events(&[ec])?)
    }
    /// gemm_sk with the verify split (CPU rows into slice 0, zeros elsewhere). Returns the partial stride used: n,
    /// or n padded to 64 rows when split (every slice on a 128-byte line).
    fn gemm_sk_vs(&self, w: *const std::ffi::c_void, x: &str, n: u32, k: u32, s: u32, m: usize, frac: f64) -> Result<u32> {
        if !self.vsplit_on() {
            self.gemm_sk(Arg::Ptr(w), x, n, k, s, m)?;
            return Ok(n);
        }
        let n_gpu = self.vsplit_rows(n, frac);
        if n_gpu == n {
            self.gemm_sk(Arg::Ptr(w), x, n, k, s, m)?;
            return Ok(n);
        }
        let ns = n.div_ceil(64) * 64;
        let pf = self.prefill.as_ref().unwrap();
        let ldx = pf.bufs[x].1 / 2;
        let job = VJob::SkM { w: w as *const u16, x: pf.bufs[x].0.ptr as *const u16, ldx, part: pf.bufs["part"].0.ptr as *mut f32, ldp: PS, n: ns as usize, s: s as usize, k: k as usize, r0: n_gpu as usize, r1: n as usize, m };
        let (ex, ec) = self.vpoint(job).unwrap();
        self.x_ready(ex)?;
        self.plaunch(
            m4(m, "gemm_bf16_sk_m"),
            &[Arg::Ptr(w), self.pr16(x, 0), self.pr("part", 0, 0, 4), Arg::U32(ns), Arg::U32(k), Arg::U32(s), Arg::U32(n_gpu), Arg::U32(m as u32), Arg::U32(ldx as u32), Arg::U32(PS as u32)],
            (n_gpu * s).div_ceil(16),
            256,
        )?;
        self.target().wait_events(&[ec])?;
        Ok(ns)
    }

    /// out[t][n] = sum_k W[n][k] X[t][k] in fp32 for T rows (the DPAS split-K GEMM with one slice; row strides in
    /// elements; K a multiple of 32): the vision tower's linear layers (P7).
    pub(super) fn gemm_f32_raw(&self, w: Arg, n: u32, k: u32, x: Arg, ldx: u32, t: u32, out: Arg, ldo: u32) -> Result<()> {
        self.plaunch("gemm3_dpas_sk", &[w, Arg::U32(n), Arg::U32(k), Arg::U32(1), x, Arg::U32(ldx), Arg::U32(t), out, Arg::U32(ldo)], n.div_ceil(256) * t.div_ceil(256), 512)
    }

    /// Split-K partials of the chunk's rows into part[m] (stride n, s slices).
    fn gemm_sk(&self, w: Arg, x: &str, n: u32, k: u32, s: u32, m: usize) -> Result<()> {
        let ldx = self.prefill.as_ref().unwrap().bufs[x].1 / 2;
        if self.dpas() && std::env::var("Q4_PF_GEMM3").map_or(true, |v| v != "0") {
            return self.plaunch(
                "gemm3_dpas_sk",
                &[w, Arg::U32(n), Arg::U32(k), Arg::U32(s), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr("part", 0, 0, 4), Arg::U32(PS as u32)],
                s * n.div_ceil(256) * (m as u32).div_ceil(256),
                512,
            );
        }
        if self.dpas() && std::env::var("Q4_PF_GEMM2_SK").is_ok_and(|v| v == "1") {
            return self.plaunch(
                "gemm2_dpas_sk",
                &[w, Arg::U32(n), Arg::U32(k), Arg::U32(s), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr("part", 0, 0, 4), Arg::U32(PS as u32)],
                s * n.div_ceil(256) * (m as u32).div_ceil(256),
                512,
            );
        }
        if self.dpas() {
            return self.plaunch(
                "gemm_dpas_sk",
                &[w, Arg::U32(n), Arg::U32(k), Arg::U32(s), self.pr16(x, 0), Arg::U32(ldx as u32), Arg::U32(m as u32), self.pr("part", 0, 0, 4), Arg::U32(PS as u32)],
                s * self.dpas_grid(n, m).0,
                self.dpas_grid(n, m).1,
            );
        }
        self.plaunch(
            m4(m, "gemm_bf16_sk_m"),
            &[w, self.pr16(x, 0), self.pr("part", 0, 0, 4), Arg::U32(n), Arg::U32(k), Arg::U32(s), Arg::U32(n), Arg::U32(m as u32), Arg::U32(ldx as u32), Arg::U32(PS as u32)],
            (n * s).div_ceil(16),
            256,
        )
    }

    /// Allocates the verify snapshots for up to `kmax` drafts (rows 0 .. kmax - 1 of a kmax + 1 row chunk).
    pub fn enable_verify(&mut self, kmax: usize) -> Result<()> {
        anyhow::ensure!(self.prefill.as_ref().is_some_and(|p| p.m_max > kmax), "prefill chunk must exceed the draft count");
        let gpu = self.gpu;
        let c = self.m.cfg.clone();
        let conv_ch = (2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim) as usize;
        let nv = c.linear_num_value_heads as usize;
        let mut gdn = vec![];
        let mut conv = vec![];
        let mut gprep = vec![];
        let defer = gdn_defer();
        for kind in &self.m.layers {
            if *kind == LayerKind::Gdn {
                gdn.push(if defer { None } else { Some(gpu.alloc(MemKind::Device, kmax * nv * 128 * 128 * 4, 256)?) });
                conv.push(Some(gpu.alloc(MemKind::Device, kmax * 3 * conv_ch * 2, 256)?));
                let pf = self.prefill.as_ref().unwrap();
                let rows = kmax + 1;
                gprep.push(if defer {
                    Some([
                        gpu.alloc(MemKind::Device, rows * pf.bufs["gqn"].1, 256)?,
                        gpu.alloc(MemKind::Device, rows * pf.bufs["gkn"].1, 256)?,
                        gpu.alloc(MemKind::Device, rows * pf.bufs["gv"].1, 256)?,
                        gpu.alloc(MemKind::Device, rows * pf.bufs["gbd"].1, 256)?,
                    ])
                } else {
                    None
                });
            } else {
                gdn.push(None);
                conv.push(None);
                gprep.push(None);
            }
        }
        let (h, hc) = (c.hidden_size as usize, c.hc_count as usize);
        let ng = c.vocab_size.div_ceil(16) as usize;
        let m = kmax + 1;
        let ple = gpu.alloc(MemKind::Device, kmax * 9 * hc * h * 2, 256)?;
        let bv = gpu.alloc(MemKind::Shared, m * ng * 4, 256)?;
        let bi = gpu.alloc(MemKind::Shared, m * ng * 4, 256)?;
        let amax = gpu.alloc(MemKind::Shared, 64, 256)?;
        let sn: Snaps<'g> = unsafe { std::mem::transmute(Snaps { kmax, gdn, conv, gprep, ple, bv, bi, amax }) };
        self.prefill.as_mut().unwrap().snaps = Some(sn);
        if self.split.is_some() && std::env::var("Q4_VSPLIT").map_or(true, |v| v != "0") {
            const NEV: u32 = 1024; // ~200 points per verify chunk (2 events each)
            let evp = gpu.event_pool(NEV, false)?;
            let evp: ze::EventPool<'g> = unsafe { std::mem::transmute(evp) };
            let pr: &ze::EventPool<'g> = unsafe { &*(&evp as *const ze::EventPool<'g>) };
            let events = (0..NEV).map(|i| pr.event(i)).collect::<ze::Result<Vec<_>>>()?;
            let si = c.shared_expert_intermediate_size as usize;
            let scale = std::env::var("Q4_VSPLIT_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            self.prefill.as_mut().unwrap().vsplit = Some(VSplit {
                _evp: evp,
                events,
                points: std::cell::RefCell::new(vec![]),
                xf: vec![0.0; m * 16384],
                sh_gu: vec![0; m * 2 * si],
                sh_hf: vec![0.0; m * si],
                scale,
                stats: Default::default(),
            });
        }
        Ok(())
    }

    /// The verify split's point for `job` (x-ready, cpu-done events), when verifying with the split on.
    fn vpoint(&self, job: VJob) -> Option<(&ze::Event<'g>, &ze::Event<'g>)> {
        if !self.verify_mode.get() {
            return None;
        }
        let vs = self.prefill.as_ref().unwrap().vsplit.as_ref()?;
        let mut pts = vs.points.borrow_mut();
        let i = pts.len();
        pts.push(job);
        Some((&vs.events[2 * i], &vs.events[2 * i + 1]))
    }
    fn vsplit_on(&self) -> bool {
        // batch steps run GPU-only (Q4_BATCH_VSPLIT=1: with the verify split): the CPU's rows grow with the batch
        // while the GPU's step time barely does (int4, 2 / 4 / 8 slots: 54.1 / 67.8 / 95.6 ms/step GPU-only vs
        // 96.9 / 69.7 / 111.5 with the split)
        self.verify_mode.get()
            && self.prefill.as_ref().is_some_and(|p| p.vsplit.is_some())
            && (!self.in_batch() || std::env::var("Q4_BATCH_VSPLIT").is_ok_and(|v| v == "1"))
    }
    /// CPU rows of a projection in the verify split: [n_gpu, n) with the boundary on a 128-byte line.
    fn vsplit_rows(&self, n: u32, frac: f64) -> u32 {
        let sc = self.prefill.as_ref().unwrap().vsplit.as_ref().map_or(0.0, |v| v.scale);
        let cpu = ((n as f64 * frac * sc) as u32 / 16) * 16;
        if cpu == 0 { n } else { (n - cpu) / 64 * 64 }
    }

    /// Serves the verify split's points in order (between emitting and syncing the chunk).
    fn serve_vsplit(&mut self) -> Result<()> {
        let pts = match self.prefill.as_ref().unwrap().vsplit.as_ref() {
            Some(v) => v.points.borrow().clone(),
            None => return Ok(()),
        };
        self.serve_points(pts)
    }
    fn serve_points(&mut self, pts: Vec<VJob>) -> Result<()> {
        if self.prefill.as_ref().unwrap().vsplit.is_none() {
            return Ok(());
        }
        if pts.is_empty() {
            return Ok(());
        }
        let si = self.m.cfg.shared_expert_intermediate_size as usize;
        let h = self.m.cfg.hidden_size as usize;
        let nvalid = tokenizer_first_unused() as usize;
        let (hq, hs) = match &self.head_i8 {
            Some(hq) => (hq.q.ptr as *const i8, hq.scale.ptr as *const f32),
            None => (std::ptr::null(), std::ptr::null()),
        };
        let pool = &self.split.as_ref().unwrap().pool;
        let vs = self.prefill.as_mut().unwrap().vsplit.as_mut().unwrap();
        let to_f = |xf: &mut Vec<f32>, x: *const u16, ldx: usize, k: usize, m: usize| {
            for t in 0..m {
                let src = unsafe { std::slice::from_raw_parts(x.add(t * ldx), k) };
                for (d, &b) in xf[t * k..(t + 1) * k].iter_mut().zip(src) {
                    *d = f32::from_bits((b as u32) << 16);
                }
            }
        };
        for (i, job) in pts.iter().enumerate() {
            let t0 = std::time::Instant::now();
            while !vs.events[2 * i].is_signalled() {
                std::hint::spin_loop();
            }
            let t1 = std::time::Instant::now();
            let kind = match job { VJob::Bf16M { .. } => "bf16m", VJob::SkM { .. } => "skm", VJob::Head { .. } => "head", VJob::Shared { .. } => "shared" };
            match *job {
                VJob::Bf16M { w, x, ldx, out, ldo, k, r0, r1, m } => {
                    to_f(&mut vs.xf, x, ldx, k, m);
                    pool.run(crate::cpu::Job::Bf16M { w, x: vs.xf.as_ptr(), out, ldo, k, m }, r0, r1, 16);
                }
                VJob::SkM { w, x, ldx, part, ldp, n, s, k, r0, r1, m } => {
                    to_f(&mut vs.xf, x, ldx, k, m);
                    for t in 0..m {
                        for j in 1..s {
                            unsafe { std::ptr::write_bytes(part.add(t * ldp + j * n + r0), 0, r1 - r0) };
                        }
                    }
                    pool.run(crate::cpu::Job::Bf16F32M { w, x: vs.xf.as_ptr(), out: part, ldo: ldp, k, m }, r0, r1, 16);
                }
                VJob::Head { x, ldx, k, r0, m, bv, bi, ldb, slot } => {
                    to_f(&mut vs.xf, x, ldx, k, m);
                    let best = pool.run_m(crate::cpu::Job::HeadI8M { q: hq, scale: hs, x: vs.xf.as_ptr(), k, m, n_valid: nvalid }, r0, nvalid.max(r0), 64);
                    for t in 0..m {
                        unsafe {
                            *bv.add(t * ldb + slot) = best[t].0;
                            *bi.add(t * ldb + slot) = best[t].1;
                        }
                    }
                }
                VJob::Shared { wgu, wdn, x, ldx, out, ldo, m } => {
                    to_f(&mut vs.xf, x, ldx, h, m);
                    pool.run(crate::cpu::Job::Bf16M { w: wgu, x: vs.xf.as_ptr(), out: vs.sh_gu.as_mut_ptr(), ldo: 2 * si, k: h, m }, 0, 2 * si, 16);
                    let bf = |b: u16| f32::from_bits((b as u32) << 16);
                    let rbf = |f: f32| bf(crate::cpu::bf16_round(f));
                    for t in 0..m {
                        for j in 0..si {
                            let g = bf(vs.sh_gu[t * 2 * si + j]);
                            vs.sh_hf[t * si + j] = rbf(rbf(g / (1.0 + (-g).exp())) * bf(vs.sh_gu[t * 2 * si + si + j]));
                        }
                    }
                    pool.run(crate::cpu::Job::Bf16M { w: wdn, x: vs.sh_hf.as_ptr(), out, ldo, k: si, m }, 0, h, 16);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            vs.events[2 * i + 1].host_signal()?;
            let e = vs.stats.entry(kind).or_insert((0, 0.0, 0.0));
            e.0 += 1;
            e.1 += (t1 - t0).as_secs_f64();
            e.2 += t1.elapsed().as_secs_f64();
        }
        Ok(())
    }
    /// Verify split statistics: (kind, points, mean wait us, mean cpu us).
    pub fn vsplit_stats(&self) -> Vec<(String, u64, f64, f64)> {
        self.prefill.as_ref().and_then(|p| p.vsplit.as_ref()).map_or(vec![], |v| {
            v.stats.iter().map(|(k, (n, w, c))| (k.to_string(), *n, w / *n as f64 * 1e6, c / *n as f64 * 1e6)).collect()
        })
    }
    fn reset_vsplit(&mut self) -> Result<()> {
        self.reset_vsplit_events(true)
    }
    fn reset_vsplit_events(&mut self, clear_points: bool) -> Result<()> {
        if let Some(vs) = self.prefill.as_ref().unwrap().vsplit.as_ref() {
            let n = vs.points.borrow().len().max(self.vpoints_used.get());
            for e in &vs.events[..2 * n] {
                e.host_reset()?;
            }
            if clear_points {
                vs.points.borrow_mut().clear();
            }
        }
        Ok(())
    }

    /// Verify (P8): runs `toks` (the last emitted token and the drafts) as one chunk at the current position and
    /// returns the greedy token after every row; the state after each row but the last is snapshotted for keep()
    /// (the GDN state is deferred: keep() replays it), so keep() must follow every verify.
    pub fn verify(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        let kmax = self.prefill.as_ref().and_then(|p| p.snaps.as_ref()).map(|s| s.kmax).context("verify not enabled")?;
        anyhow::ensure!(toks.len() >= 2 && toks.len() <= kmax + 1, "verify takes 2 ..= kmax + 1 rows");
        let m = toks.len();
        self.ensure_grid(self.pos as usize + m - 1);
        self.prefill_host(toks)?;
        let replay = std::env::var("Q4_VERIFY_REPLAY").map_or(true, |v| v != "0") && self.prof_events.is_empty();
        self.prefill.as_ref().unwrap().nsnap.set(m as u32 - 1);
        self.verify_mode.set(true);
        let r = (|| -> Result<()> {
            if !replay {
                self.emit_chunk(m, true)?;
                self.serve_vsplit()?;
                self.list.host_sync()?;
                self.reset_vsplit()?;
                if !self.prof_events.is_empty() {
                    self.collect_prefill_profile()?;
                }
                return Ok(());
            }
            if self.prefill.as_ref().unwrap().vreg[m].is_none() {
                // record the m-row verify once (its split points registered once, kept with the list)
                if let Some(vs) = self.prefill.as_ref().unwrap().vsplit.as_ref() {
                    vs.points.borrow_mut().clear();
                }
                let saved = self.reg.take();
                self.reg = Some(self.gpu.list(true)?);
                self.recording.set(true);
                let e = self.emit_chunk(m, true);
                self.recording.set(false);
                let l = self.reg.take().unwrap();
                self.reg = saved;
                e?;
                l.close()?;
                let pts = self.prefill.as_ref().unwrap().vsplit.as_ref().map_or(vec![], |v| std::mem::take(&mut *v.points.borrow_mut()));
                self.prefill.as_mut().unwrap().vreg[m] = Some((l, pts));
            }
            let pts = self.prefill.as_ref().unwrap().vreg[m].as_ref().unwrap().1.clone();
            self.vpoints_used.set(pts.len());
            self.gpu.submit(&self.prefill.as_ref().unwrap().vreg[m].as_ref().unwrap().0, &self.fence)?;
            self.serve_points(pts)?;
            self.fence.wait().map_err(|e| anyhow::anyhow!("{e} (verify, slot {}, pos {})", self.seq, self.pos))?;
            self.fence.reset()?;
            self.reset_vsplit_events(false)
        })();
        self.verify_mode.set(false);
        self.prefill.as_ref().unwrap().nsnap.set(0);
        r?;
        self.nan_check("verify");
        self.pos += m as u32;
        let sn = self.prefill.as_ref().unwrap().snaps.as_ref().unwrap();
        Ok(sn.amax.as_slice::<u32>()[..toks.len()].to_vec())
    }

    /// Host side of a batch step: row t = (sequence slot, its next token) at that slot's position (control block with
    /// the slot, RoPE tables, n-gram rows); the tokens join their slots' histories.
    fn prefill_host_rows(&mut self, rows: &[(usize, u32)]) -> Result<()> {
        let c = self.m.cfg.clone();
        for &(s, tok) in rows {
            anyhow::ensure!((self.seq_pos_hist(s).0 as usize) < self.max_ctx, "sequence slot {s}: context full");
            self.seq_push(s, tok);
        }
        let mut per = vec![];
        for &(s, tok) in rows {
            let (pos, hist) = self.seq_pos_hist(s);
            let ng = self.ngram_rows_of(hist);
            let (cs, sn) = self.cos_sin3(self.seq_rope(s, pos));
            let blk = pos + 1 - c.indexer_compress_ratio.min(pos + 1);
            let (csb, snb) = self.cos_sin3(self.seq_rope(s, blk));
            per.push((pos, tok, s as u32, ng, cs, sn, csb, snb));
        }
        let ple_map = self.w.ple_map.as_ref();
        let pf = self.prefill.as_mut().unwrap();
        for (t, (pos, tok, s, ng, cs, sn, csb, snb)) in per.into_iter().enumerate() {
            let put16 = |b: &mut (Buf<'g>, usize), v: &[u16]| {
                let x = b.0.as_slice_mut::<u16>();
                let o = t * b.1 / 2;
                x[o..o + v.len()].copy_from_slice(v);
            };
            {
                let (b, stride) = pf.bufs.get_mut("vrow").unwrap();
                b.as_slice_mut::<u32>()[t * *stride / 4] = u32::MAX;
            }
            {
                let (b, stride) = pf.bufs.get_mut("ctl").unwrap();
                let x = b.as_slice_mut::<u32>();
                let o = t * *stride / 4;
                x[o..o + 4].copy_from_slice(&[pos, tok, s, 0]);
            }
            put16(pf.bufs.get_mut("cs").unwrap(), &cs);
            put16(pf.bufs.get_mut("sn").unwrap(), &sn);
            put16(pf.bufs.get_mut("csb").unwrap(), &csb);
            put16(pf.bufs.get_mut("snb").unwrap(), &snb);
            {
                let (b, stride) = pf.bufs.get_mut("ple_rows").unwrap();
                let x = b.as_slice_mut::<u64>();
                let o = t * *stride / 8;
                x[o..o + 16].copy_from_slice(&ng);
            }
            if let Some(pm) = ple_map {
                stage_ple_rows(pm, pf, t, &ng);
            }
        }
        pf.chunk_media.set(false);
        Ok(())
    }

    /// Continuous batching: one decode step for several sequences, row t = (sequence slot, the token to run at its
    /// position): distinct slots, each after its prefill. The step runs on the verify machinery (M-row GEMMs and
    /// experts read every weight once for all rows, per-row int8 head argmax, verify CPU split) with each row's
    /// attention / GDN / PLE on its own slot's state; recorded once per row-slot list (16 kept, LRU). Returns every
    /// row's greedy next token. Needs enable_verify(>= rows - 1).
    pub fn step_batch(&mut self, rows: &[(usize, u32)]) -> Result<Vec<u32>> {
        self.step_batch_l(rows, false)
    }

    /// As step_batch; with `logits` every row's bf16 logits are also kept (batch_logits_row; the head then runs
    /// without the CPU split).
    pub fn step_batch_l(&mut self, rows: &[(usize, u32)], logits: bool) -> Result<Vec<u32>> {
        let m = rows.len();
        let kmax = self.prefill.as_ref().and_then(|p| p.snaps.as_ref()).map(|s| s.kmax).context("step_batch needs enable_verify")?;
        anyhow::ensure!(m >= 1 && m <= kmax + 1 && m <= 8, "batch of {m} rows (max {})", (kmax + 1).min(8));
        let slots: Vec<usize> = rows.iter().map(|r| r.0).collect();
        anyhow::ensure!(slots.iter().enumerate().all(|(i, s)| *s < self.nseq && !slots[..i].contains(s)), "batch rows need distinct sequence slots");
        self.prefill_host_rows(rows)?;
        self.prefill.as_ref().unwrap().nsnap.set(0);
        self.verify_mode.set(true);
        self.batch_logits.set(logits);
        *self.batch_rows.borrow_mut() = Some(slots.clone());
        let r = (|| -> Result<()> {
            if dbg_on() {
                // hang hunting: the batch step eagerly on the immediate list (every launch checked)
                self.emit_chunk(m, true)?;
                return Ok(self.list.host_sync()?);
            }
            let i = match self.blists.iter().position(|b| b.0 == slots && b.3 == logits) {
                Some(i) => i,
                None => {
                    if let Some(vs) = self.prefill.as_ref().unwrap().vsplit.as_ref() {
                        vs.points.borrow_mut().clear();
                    }
                    let saved = self.reg.take();
                    self.reg = Some(self.gpu.list(true)?);
                    self.recording.set(true);
                    let e = self.emit_chunk(m, true);
                    self.recording.set(false);
                    let l = self.reg.take().unwrap();
                    self.reg = saved;
                    e?;
                    l.close()?;
                    let pts = self.prefill.as_ref().unwrap().vsplit.as_ref().map_or(vec![], |v| std::mem::take(&mut *v.points.borrow_mut()));
                    if self.blists.len() >= 16 {
                        self.blists.remove(0);
                    }
                    self.blists.push((slots.clone(), l, pts, logits));
                    self.blists.len() - 1
                }
            };
            let e = self.blists.remove(i);
            self.blists.push(e);
            let pts = self.blists.last().unwrap().2.clone();
            self.vpoints_used.set(pts.len());
            self.gpu.submit(&self.blists.last().unwrap().1, &self.fence)?;
            self.serve_points(pts)?;
            self.fence.wait().map_err(|e| anyhow::anyhow!("{e} (batch step, rows {rows:?})"))?;
            self.fence.reset()?;
            self.reset_vsplit_events(false)
        })();
        self.verify_mode.set(false);
        self.batch_logits.set(false);
        *self.batch_rows.borrow_mut() = None;
        r?;
        for &(s, _) in rows {
            self.seq_advance(s, 1);
        }
        self.nan_check("batch step");
        let sn = self.prefill.as_ref().unwrap().snaps.as_ref().unwrap();
        Ok(sn.amax.as_slice::<u32>()[..m].to_vec())
    }

    /// After verify of `m` rows, keeps the first `r` (1 ..= m): restores the state after row r - 1 and rewinds the
    /// position / history. KV and indexer entries past it are overwritten later.
    pub fn keep(&mut self, r: usize, m: usize) -> Result<()> {
        anyhow::ensure!(r >= 1 && r <= m);
        if self.prefill.as_ref().unwrap().snaps.as_ref().is_some_and(|sn| sn.gprep.iter().any(|g| g.is_some())) {
            // deferred GDN state: the recurrence over the kept rows from the pre-verify state
            let c = self.m.cfg.clone();
            let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
            for l in 0..self.m.layers.len() {
                let Some(b) = self.prefill.as_ref().unwrap().snaps.as_ref().unwrap().gprep[l].as_ref() else { continue };
                let args = [Arg::Ptr(b[0].ptr), Arg::Ptr(b[1].ptr), Arg::Ptr(b[2].ptr), Arg::Ptr(b[3].ptr), Arg::Ptr(self.sp(self.rec_state[l].as_ref().unwrap())), Arg::U32(nk), Arg::U32(nv), Arg::U32(r as u32)];
                self.plaunch("gdn_scan_state_m", &args, nv * 4, 128)?;
            }
            if r == m {
                self.list.host_sync()?;
            }
        }
        if r == m {
            return Ok(());
        }
        let c = self.m.cfg.clone();
        let conv_ch = (2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim) as usize;
        let nv = c.linear_num_value_heads as usize;
        let new_pos = self.pos - (m - r) as u32;
        let a = r - 1;
        {
            let sn = self.prefill.as_ref().unwrap().snaps.as_ref().unwrap();
            let sb = nv * 128 * 128 * 4;
            for (l, kind) in self.m.layers.iter().enumerate() {
                if *kind != LayerKind::Gdn {
                    continue;
                }
                if let Some(g) = sn.gdn[l].as_ref() {
                    self.list.copy(self.sp(self.rec_state[l].as_ref().unwrap()), unsafe { (g.ptr as *const u8).add(a * sb) } as *const std::ffi::c_void, sb, None, &[])?;
                }
                let cb = 3 * conv_ch * 2;
                let cs = self.conv_state[l].as_ref().unwrap();
                let dst = unsafe { (self.sp(cs) as *mut u8).add((new_pos & 1) as usize * cb) } as *mut std::ffi::c_void;
                self.list.copy(dst, unsafe { (sn.conv[l].as_ref().unwrap().ptr as *const u8).add(a * cb) } as *const std::ffi::c_void, cb, None, &[])?;
            }
            let pb = 9 * (c.hc_count * c.hidden_size) as usize * 2;
            self.list.copy(self.sp(&self.ple_hist), unsafe { (sn.ple.ptr as *const u8).add(a * pb) } as *const std::ffi::c_void, pb, None, &[])?;
        }
        self.list.host_sync()?;
        self.pos = new_pos;
        let hl = self.history.len() - (m - r);
        self.history.truncate(hl);
        Ok(())
    }

    /// MTP catch-up after verify (c0ven): the MTP layer over every kept row of the verify chunk (row j: the target
    /// streams of row j and token j + 1 = `ids[j]`, at row j's position), so the MTP KV has no holes; the last row's
    /// MTP output is the next draft (returned). The streams of that row are left in the decode R (draft chain).
    pub fn mtp_catchup(&mut self, ids: &[u32]) -> Result<u32> {
        self.prefill.as_ref().unwrap().force_scalar.set(true);
        let r = self.mtp_chunk(ids, true);
        self.prefill.as_ref().unwrap().force_scalar.set(false);
        r
    }

    /// The MTP backbone input from row `r` of the last chunk (the streams R after the last layer).
    pub fn mtp_hidden_from_row(&mut self, r: usize) -> Result<()> {
        let (b, stride) = &self.prefill.as_ref().unwrap().bufs["R"];
        let src = unsafe { (b.ptr as *const u8).add(r * stride) } as *const std::ffi::c_void;
        let n = self.bufs["mtp_R"].size.min(*stride);
        self.list.copy(self.bufs["mtp_R"].ptr, src, n, None, &[])?;
        Ok(self.list.host_sync()?)
    }

    /// Prefill with the MTP layer (P8): every chunk, then the MTP layer over the chunk's rows (row t: the target
    /// streams of row t and token t + 1, at row t's position). Returns (greedy token after the prompt, first draft).
    pub fn prefill_mtp(&mut self, tokens: &[u32]) -> Result<(u32, u32)> {
        let m_max = self.prefill.as_ref().map(|p| p.m_max).context("prefill not enabled")?;
        anyhow::ensure!(self.mtp.is_some(), "MTP not enabled");
        let chunks: Vec<&[u32]> = tokens.chunks(m_max).collect();
        let (mut next, mut draft) = (0, 0);
        for (i, chunk) in chunks.iter().enumerate() {
            let last = i + 1 == chunks.len();
            next = self.prefill_chunk(chunk, last)?;
            let mut ids: Vec<u32> = chunk[1..].to_vec();
            ids.push(if last { next } else { chunks[i + 1][0] });
            draft = self.mtp_chunk(&ids, last)?;
        }
        Ok((next, draft))
    }

    /// The MTP layer over the last chunk's rows (positions / RoPE rows as the chunk; `ids` = each row's next token).
    /// With `head`: the MTP mixer + head on the last row (the draft) and its streams copied to the decode R.
    pub(super) fn mtp_chunk(&mut self, ids: &[u32], head: bool) -> Result<u32> {
        let m = ids.len();
        {
            let (b, _) = self.prefill.as_mut().unwrap().bufs.get_mut("mtp_ids").unwrap();
            b.as_slice_mut::<u32>()[..m].copy_from_slice(ids);
        }
        let c = self.m.cfg.clone();
        let (h, hc, lr) = (c.hidden_size, c.hc_count, c.hc_lowrank);
        let eps = c.rms_norm_eps as f32;
        let rot = (c.head_dim as f64 * c.partial_rotary_factor) as u32;
        let l = self.m.layers.len();
        let p = "mtp.layers.0";
        // fusion (R holds the target streams of the rows)
        self.rmsnorm_m("R", self.wp("mtp.pre_fc_norm_hidden.weight")?, "mtp_Rn", hc * h, 1, m)?;
        self.plaunch("mtp_embed_m", &[self.wp("model.language_model.embed_tokens.weight")?, self.pr("mtp_ids", 0, 0, 4), self.pr16("mtp_e", 0), Arg::U32(self.ld("mtp_e", 2)), Arg::U32(h), Arg::U32(m as u32)], (h * m as u32).div_ceil(256), 256)?;
        self.rmsnorm_m("mtp_e", self.wp("mtp.pre_fc_norm_embedding.weight")?, "mtp_en", h, 1, m)?;
        self.gemm(self.wp("mtp.fc_embedding.weight")?, "mtp_en", "mtp_E", h, h, m)?;
        self.gemm_ld(self.wp("mtp.fc_hidden.weight")?, "mtp_Rn", h as usize, "mtp_Y", h as usize, h, h, m * hc as usize)?;
        self.plaunch(
            "mtp_combine_m",
            &[self.pr16("mtp_E", 0), Arg::U32(self.ld("mtp_E", 2)), self.pr16("mtp_Y", 0), Arg::U32(h), self.pr16("R", 0), Arg::U32(self.ld("R", 2)), Arg::U32(h), Arg::U32(hc), Arg::U32(m as u32)],
            (h * hc * m as u32).div_ceil(256),
            256,
        )?;
        // the MTP decoder layer on the rows
        self.rmsnorm_m("R", self.wp(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?, "n", h, hc, m)?;
        self.hc_pre_m(&format!("{p}.attn_hyper_connection"), true, m)?;
        self.attn_m(p, l, rot, eps, m)?;
        self.plaunch("part_sum_m", &[self.pr("part", 0, 0, 4), Arg::U32(PS as u32), Arg::U32(OUT_SK), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), Arg::U32(h), Arg::U32(m as u32)], (h * m as u32).div_ceil(256), 256)?;
        self.plaunch(
            "hc_inject_o_m",
            &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)),
              self.wp(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?, self.pr16("n", 0), Arg::U32(self.ld("n", 2)), Arg::U32(h), Arg::F32(eps), Arg::U32(hc)],
            hc * m as u32,
            512,
        )?;
        self.hc_pre_m(&format!("{p}.mlp_hyper_connection"), true, m)?;
        self.moe_m(p, l, Some("mtp.hyper_connection_mixer"), m)?;
        if head {
            // the last row: MTP mixer + shared head on the decode buffers; its streams -> decode R (draft chain)
            let t = m - 1;
            let pre = "mtp.hyper_connection_mixer";
            self.launch("gemv_bf16_sk", &[self.wp(&format!("{pre}.input_mix_weight_down.weight"))?, self.pr16("n", t), self.p("part"), Arg::U32(lr), Arg::U32(hc * h), Arg::U32(hc), Arg::U32(lr)], (lr * hc).div_ceil(16), 256)?;
            self.launch(
                "hc_up_mix_sk",
                &[self.wp(&format!("{pre}.input_mix_weight_up.weight"))?, self.p("part"), Arg::U32(hc), self.pr16("n", t), self.p("mixed"), self.p("inj"), Arg::U32(h), Arg::U32(hc), Arg::U32(lr), Arg::U32(0), Arg::U32(lr), Arg::U32(16)],
                h / 16,
                256,
            )?;
            self.draft_head()?;
            let (b, stride) = &self.prefill.as_ref().unwrap().bufs["R"];
            let src = unsafe { (b.ptr as *const u8).add(t * stride) } as *const std::ffi::c_void;
            self.list.copy(self.bufs["R"].ptr, src, self.bufs["R"].size.min(*stride), None, &[])?;
        }
        self.sync_probe("mtp chunk")?;
        self.nan_check("mtp chunk");
        Ok(if head { self.bufs["amax"].as_slice::<u32>()[0] } else { 0 })
    }

    /// Runs the prompt through the model in chunks; returns the greedy token after the last prompt token (as `step`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        let m_max = self.prefill.as_ref().map(|p| p.m_max).context("prefill not enabled")?;
        let mut next = 0;
        for (i, chunk) in tokens.chunks(m_max).enumerate() {
            let last = (i + 1) * m_max >= tokens.len();
            next = self.prefill_chunk(chunk, last)?;
        }
        Ok(next)
    }

    pub(super) fn prefill_chunk(&mut self, toks: &[u32], last: bool) -> Result<u32> {
        let m = toks.len();
        self.prefill_host(toks)?;
        self.emit_chunk(m, last)?;
        if self.verify_mode.get() {
            self.serve_vsplit()?;
        }
        self.sync_probe("prefill chunk")?;
        if self.verify_mode.get() {
            self.reset_vsplit()?;
        }
        if !self.prof_events.is_empty() {
            self.collect_prefill_profile()?;
        }
        self.nan_check("prefill chunk");
        self.pos += m as u32;
        Ok(if last { self.bufs["amax"].as_slice::<u32>()[0] } else { 0 })
    }

    /// Host side of a chunk at the current position, as step(): history, control blocks, RoPE rows, n-gram rows.
    fn prefill_host(&mut self, toks: &[u32]) -> Result<()> {
        let m = toks.len();
        anyhow::ensure!(self.pos as usize + m <= self.max_ctx, "context full");
        let c = self.m.cfg.clone();
        // host side per token, as step(): history, control block, RoPE tables, n-gram rows
        let mut media = false;
        for (t, &tok) in toks.iter().enumerate() {
            let idx = self.pos as usize + t;
            let vr = self.req_media.iter().find(|m| idx >= m.0 && idx < m.0 + m.1).map_or(u32::MAX, |m| (m.2 + idx - m.0) as u32);
            media |= vr != u32::MAX;
            {
                let (b, stride) = self.prefill.as_mut().unwrap().bufs.get_mut("vrow").unwrap();
                b.as_slice_mut::<u32>()[t * *stride / 4] = vr;
            }
            self.history.push(tok);
            let pos = idx as u32;
            let (cs, sn) = self.cos_sin(pos);
            let blk = pos + 1 - c.indexer_compress_ratio.min(pos + 1);
            let (csb, snb) = self.cos_sin(blk);
            let rows = self.ngram_rows();
            let pf = self.prefill.as_mut().unwrap();
            let put16 = |b: &mut (Buf<'g>, usize), v: &[u16]| {
                let s = b.0.as_slice_mut::<u16>();
                let o = t * b.1 / 2;
                s[o..o + v.len()].copy_from_slice(v);
            };
            {
                let (b, stride) = pf.bufs.get_mut("ctl").unwrap();
                let s = b.as_slice_mut::<u32>();
                let o = t * *stride / 4;
                s[o..o + 4].copy_from_slice(&[pos, tok, pos, 0]);
            }
            put16(pf.bufs.get_mut("cs").unwrap(), &cs);
            put16(pf.bufs.get_mut("sn").unwrap(), &sn);
            put16(pf.bufs.get_mut("csb").unwrap(), &csb);
            put16(pf.bufs.get_mut("snb").unwrap(), &snb);
            {
                let (b, stride) = pf.bufs.get_mut("ple_rows").unwrap();
                let s = b.as_slice_mut::<u64>();
                let o = t * *stride / 8;
                s[o..o + 16].copy_from_slice(&rows);
            }
            if let Some(pm) = self.w.ple_map.as_ref() {
                stage_ple_rows(pm, pf, t, &rows);
            }
        }
        self.prefill.as_ref().unwrap().chunk_media.set(media);
        Ok(())
    }

    fn emit_chunk(&self, m: usize, last: bool) -> Result<()> {
        let c = self.m.cfg.clone();
        let lm = "model.language_model";
        let (h, hc, lr) = (c.hidden_size, c.hc_count, c.hc_lowrank);
        let eps = c.rms_norm_eps as f32;
        let rot = (c.head_dim as f64 * c.partial_rotary_factor) as u32;
        let ctl = |t: usize| self.pr("ctl", t, 0, 4);
        if self.batched() {
            self.plaunch("embed_m", &[self.wp(&format!("{lm}.embed_tokens.weight"))?, self.pr16("R", 0), Arg::U32(self.ld("R", 2)), Arg::U32(h), Arg::U32(hc), ctl(0), Arg::U32(m as u32)], (h * m as u32).div_ceil(256), 256)?;
        } else {
            for t in 0..m {
                self.launch("embed", &[self.wp(&format!("{lm}.embed_tokens.weight"))?, self.pr16("R", t), Arg::U32(h), Arg::U32(hc), ctl(t)], h.div_ceil(256), 256)?;
            }
        }
        // image tokens: the vision tower's embeddings replace the token embeddings (masked_scatter)
        if self.prefill.as_ref().unwrap().chunk_media.get() && std::env::var("Q4_DBG_NO_MEDIA").is_err() {
            let me = self.media_emb.as_ref().context("image tokens without media embeddings")?;
            self.plaunch(
                "embed_media_m",
                &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), Arg::Ptr(me.ptr), self.pr("vrow", 0, 0, 4), Arg::U32(self.ld("vrow", 4)), Arg::U32(h), Arg::U32(hc), Arg::U32(m as u32)],
                (h * m as u32).div_ceil(256),
                256,
            )?;
        }
        let nl = self.m.layers.len();
        for (l, kind) in self.m.layers.iter().enumerate() {
            let p = format!("{lm}.layers.{l}");
            if l as u32 == self.m.ple_layer {
                if self.batched() {
                    self.ple_m(&p, m)?;
                } else {
                    for t in 0..m {
                        self.ple_tok(&p, t)?;
                    }
                }
            }
            if (l == 0 || l as u32 == self.m.ple_layer) && self.batched() {
                self.rmsnorm_m("R", self.wp(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?, "n", h, hc, m)?;
            } else if l == 0 || l as u32 == self.m.ple_layer {
                for t in 0..m {
                    self.rmsnorm(self.pr16("R", t), self.wp(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?, self.pr16("n", t), hc, h, false)?;
                }
            }
            self.hc_pre_m(&format!("{p}.attn_hyper_connection"), true, m)?;
            match kind {
                LayerKind::Gdn => self.gdn_m(&p, l, eps, m)?,
                LayerKind::Attn => self.attn_m(&p, l, rot, eps, m)?,
            }
            if self.batched() && std::env::var("Q4_PF_INJ_FUSED").map_or(true, |v| v != "1") {
                self.plaunch("part_sum_m", &[self.pr("part", 0, 0, 4), Arg::U32(PS as u32), Arg::U32(OUT_SK), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), Arg::U32(h), Arg::U32(m as u32)], (h * m as u32).div_ceil(256), 256)?;
                self.plaunch(
                    "hc_inject_o_m",
                    &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)),
                      self.wp(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?, self.pr16("n", 0), Arg::U32(self.ld("n", 2)), Arg::U32(h), Arg::F32(eps), Arg::U32(hc)],
                    hc * m as u32,
                    512,
                )?;
            } else if self.batched() {
                self.plaunch(
                    "hc_inject_norm_ws_m",
                    &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), self.pr("part", 0, 0, 4), Arg::U32(PS as u32), Arg::U32(OUT_SK), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)),
                      self.wp(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?, self.pr16("n", 0), Arg::U32(self.ld("n", 2)), Arg::U32(h), Arg::F32(eps), Arg::U32(hc)],
                    hc * m as u32,
                    512,
                )?;
            } else {
            for t in 0..m {
                self.launch(
                    "hc_inject_norm_ws",
                    &[self.pr16("R", t), self.pr("part", t, 0, 4), Arg::U32(OUT_SK), self.pr16("mixed", t), self.pr16("inj", t),
                      self.wp(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?, self.pr16("n", t), Arg::U32(h), Arg::F32(eps)],
                    hc,
                    512,
                )?;
            }
            }
            self.hc_pre_m(&format!("{p}.mlp_hyper_connection"), true, m)?;
            let next = if l + 1 == nl {
                Some(format!("{lm}.hyper_connection_mixer"))
            } else if (l + 1) as u32 == self.m.ple_layer {
                None
            } else {
                Some(format!("{lm}.layers.{}.attn_hyper_connection", l + 1))
            };
            self.moe_m(&p, l, next.as_deref(), m)?;
        }
        if self.prefill.as_ref().unwrap().nsnap.get() > 0 || self.verify_mode.get() {
            // verify: the mixer for every row, then the int8 head and its argmax per row
            self.hc_pre_m(&format!("{lm}.hyper_connection_mixer"), false, m)?;
            let hq = self.head_i8.as_ref().context("verify needs the int8 head")?;
            let sn = self.prefill.as_ref().unwrap().snaps.as_ref().context("verify not enabled")?;
            let ng = c.vocab_size.div_ceil(16);
            // with the verify split the CPU takes the head's tail rows; its per-row best goes to slot ng_gpu
            let gpu_rows = match (self.vsplit_on() && !self.batch_logits.get(), self.split.as_ref()) {
                (true, Some(sp)) => sp.head_gpu_rows,
                _ => c.vocab_size,
            };
            let ng_gpu = gpu_rows.div_ceil(16);
            let hev = if gpu_rows < c.vocab_size {
                let job = VJob::Head { x: self.prefill.as_ref().unwrap().bufs["mixed"].0.ptr as *const u16, ldx: self.ld("mixed", 2) as usize, k: h as usize, r0: gpu_rows as usize, m,
                                       bv: sn.bv.ptr as *mut f32, bi: sn.bi.ptr as *mut u32, ldb: ng as usize, slot: ng_gpu as usize };
                let ev = self.vpoint(job).unwrap();
                self.x_ready(ev.0)?;
                Some(ev)
            } else {
                None
            };
            self.plaunch(
                "head_i8_amax_m",
                &[Arg::Ptr(hq.q.ptr), Arg::Ptr(hq.scale.ptr), self.pr16("mixed", 0), Arg::U32(self.ld("mixed", 2)), Arg::U32(gpu_rows), Arg::U32(h), Arg::U32(tokenizer_first_unused()), Arg::U32(m as u32),
                  Arg::Ptr(sn.bv.ptr), Arg::Ptr(sn.bi.ptr), Arg::U32(ng),
                  if self.batch_logits.get() { Arg::Ptr(self.bufs["blogits"].ptr) } else { Arg::Ptr(std::ptr::null()) }, Arg::U32(c.vocab_size)],
                ng_gpu,
                256,
            )?;
            let nres = if let Some((_, ec)) = hev {
                self.target().wait_events(&[ec])?;
                ng_gpu + 1
            } else {
                ng
            };
            for t in 0..m {
                let off = |b: &Buf<'g>, esz: usize| Arg::Ptr(unsafe { (b.ptr as *const u8).add(t * ng as usize * esz) } as *const std::ffi::c_void);
                let am = Arg::Ptr(unsafe { (sn.amax.ptr as *const u8).add(t * 4) } as *const std::ffi::c_void);
                self.launch("argmax_final", &[off(&sn.bv, 4), off(&sn.bi, 4), Arg::U32(nres), am], 1, 1024)?;
            }
            return Ok(());
        }
        if !last {
            return Ok(());
        }
        // final mixer + head for the last row only, on the decode buffers (no split points)
        let t = m - 1;
        let pre = format!("{lm}.hyper_connection_mixer");
        self.launch("gemv_bf16_sk", &[self.wp(&format!("{pre}.input_mix_weight_down.weight"))?, self.pr16("n", t), self.p("part"), Arg::U32(lr), Arg::U32(hc * h), Arg::U32(hc), Arg::U32(lr)], (lr * hc).div_ceil(16), 256)?;
        self.launch(
            "hc_up_mix_sk",
            &[self.wp(&format!("{pre}.input_mix_weight_up.weight"))?, self.p("part"), Arg::U32(hc), self.pr16("n", t), self.p("mixed"), self.p("inj"), Arg::U32(h), Arg::U32(hc), Arg::U32(lr), Arg::U32(0), Arg::U32(lr), Arg::U32(16)],
            h / 16,
            256,
        )?;
        match &self.head_i8 {
            Some(hq) => {
                let ng = c.vocab_size.div_ceil(16);
                self.launch("gemv_i8_head_amax", &[Arg::Ptr(hq.q.ptr), Arg::Ptr(hq.scale.ptr), self.p("mixed"), self.p("logits"), Arg::U32(c.vocab_size), Arg::U32(h), Arg::U32(tokenizer_first_unused()), self.p("amax_v"), self.p("amax_i")], ng, 256)?;
                self.launch("argmax_final", &[self.p("amax_v"), self.p("amax_i"), Arg::U32(ng), self.p("amax")], 1, 1024)?;
            }
            None => {
                self.gemv(self.wp("lm_head.weight")?, self.p("mixed"), self.p("logits"), c.vocab_size, h)?;
                self.launch("argmax", &[self.p("logits"), Arg::U32(tokenizer_first_unused()), ctl(t), self.p("amax")], 1, 1024)?;
            }
        }
        Ok(())
    }

    /// HC pre (down||inject split-K GEMM over the chunk, then per-token up/mix), as hc_pre with the fused up/mix.
    fn hc_pre_m(&self, prefix: &str, inject: bool, m: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (h, hc, lr) = (c.hidden_size, c.hc_count, c.hc_lowrank);
        let ninj = if inject { hc } else { 0 };
        let wraw = if inject { self.w.group(&format!("{prefix}.down_inject"))? } else { self.w.ptr(&format!("{prefix}.input_mix_weight_down.weight"))? };
        let w = Arg::Ptr(wraw);
        let nrows = lr + ninj;
        let hfrac = self.split.as_ref().map_or(0.0, |s| s.hc_frac);
        let stride = self.gemm_sk_vs(wraw, "n", nrows, hc * h, hc, m, hfrac)?;
        let _ = w;
        if self.dpas() {
            // t / inject gates, U = W_up t on DPAS, then the mix
            self.plaunch(
                "hc_down_act_m",
                &[self.pr("part", 0, 0, 4), Arg::U32(hc), Arg::U32(PS as u32), Arg::U32(stride), self.pr16("t", 0), Arg::U32(self.ld("t", 2)), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)),
                  Arg::U32(lr), Arg::U32(ninj), Arg::U32(hc), Arg::U32(m as u32)],
                (nrows * m as u32).div_ceil(256),
                256,
            )?;
            self.gemm(self.wp(&format!("{prefix}.input_mix_weight_up.weight"))?, "t", "u", hc * h, lr, m)?;
            return self.plaunch(
                "hc_mix_m",
                &[self.pr16("u", 0), Arg::U32(self.ld("u", 2)), self.pr16("n", 0), Arg::U32(self.ld("n", 2)), self.pr16("mixed", 0), Arg::U32(self.ld("mixed", 2)), Arg::U32(h), Arg::U32(hc), Arg::U32(m as u32)],
                (h * m as u32).div_ceil(256),
                256,
            );
        }
        if std::env::var("Q4_PF_UPMIX_TOK").map_or(true, |v| v != "1") {
            // one launch over the chunk: W_up read once
            let pf = self.prefill.as_ref().unwrap();
            let (ldn, ldm, ldi) = (pf.bufs["n"].1 / 2, pf.bufs["mixed"].1 / 2, pf.bufs["inj"].1 / 2);
            return self.plaunch(
                "hc_up_mix_sk_m",
                &[self.wp(&format!("{prefix}.input_mix_weight_up.weight"))?, self.pr("part", 0, 0, 4), Arg::U32(hc), Arg::U32(PS as u32), self.pr16("n", 0), Arg::U32(ldn as u32),
                  self.pr16("mixed", 0), Arg::U32(ldm as u32), self.pr16("inj", 0), Arg::U32(ldi as u32), Arg::U32(h), Arg::U32(hc), Arg::U32(lr), Arg::U32(ninj), Arg::U32(stride), Arg::U32(m as u32)],
                h / 16,
                256,
            );
        }
        for t in 0..m {
            self.launch(
                "hc_up_mix_sk",
                &[self.wp(&format!("{prefix}.input_mix_weight_up.weight"))?, self.pr("part", t, 0, 4), Arg::U32(hc), self.pr16("n", t), self.pr16("mixed", t), self.pr16("inj", t),
                  Arg::U32(h), Arg::U32(hc), Arg::U32(lr), Arg::U32(ninj), Arg::U32(stride), Arg::U32(16)],
                h / 16,
                256,
            )?;
        }
        Ok(())
    }

    fn gdn_m(&self, p: &str, l: usize, eps: f32, m: usize) -> Result<()> {
        let c = &self.m.cfg;
        let a = format!("{p}.linear_attn");
        let h = c.hidden_size;
        let conv_ch = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
        let nv = c.linear_num_value_heads;
        let vd = nv * 128;
        let gfrac = self.split.as_ref().map_or(0.0, |s| s.gdn_frac);
        self.gemm_vs(self.w.group(&format!("{p}.gdn_in"))?, "mixed", "gdn_in", conv_ch + vd + 2 * nv, h, m, gfrac)?;
        if self.in_batch() {
            // continuous batching: every row is its own sequence (its slot's conv windows and recurrent state)
            for t in 0..m {
                let g = |o: u32| self.pr("gdn_in", t, o as usize, 2);
                self.launch(
                    "gdn_conv_recur_v2",
                    &[g(0), Arg::Ptr(self.rsp(self.conv_state[l].as_ref().unwrap(), t)), self.wp(&format!("{a}.conv1d.weight"))?, g(conv_ch + vd), g(conv_ch + vd + nv), self.wp(&format!("{a}.A_log"))?,
                      self.wp(&format!("{a}.dt_bias"))?, Arg::Ptr(self.rsp(self.rec_state[l].as_ref().unwrap(), t)), self.pr16("core", t), Arg::U32(c.linear_num_key_heads), Arg::U32(nv), self.pr("ctl", t, 0, 4)],
                    nv * 4,
                    128,
                )?;
            }
            self.plaunch(
                "gdn_gated_norm_m",
                &[self.pr16("core", 0), Arg::U32(self.ld("core", 2)), self.pr("gdn_in", 0, conv_ch as usize, 2), Arg::U32(self.ld("gdn_in", 2)), self.wp(&format!("{a}.norm.weight"))?,
                  self.pr16("gated", 0), Arg::U32(self.ld("gated", 2)), Arg::F32(eps), Arg::U32(nv)],
                nv * m as u32,
                128,
            )?;
            return self.gemm_sk_vs(self.w.ptr(&format!("{a}.out_proj.weight"))?, "gated", h, vd, OUT_SK, m, self.split.as_ref().map_or(0.0, |s| s.out_frac)).map(|_| ());
        }
        let cst = Arg::Ptr(self.sp(self.conv_state[l].as_ref().unwrap()));
        let rs = Arg::Ptr(self.sp(self.rec_state[l].as_ref().unwrap()));
        // (verify keeps the v3 path: only it snapshots the GDN state for the rollback of rejected drafts)
        if self.batched() && (std::env::var("Q4_PF_GDN_V2").map_or(true, |v| v != "1") || self.prefill.as_ref().unwrap().nsnap.get() > 0) {
            let nk = c.linear_num_key_heads;
            let ldg = self.ld("gdn_in", 2);
            let pf = self.prefill.as_ref().unwrap();
            let nsnap = pf.nsnap.get();
            // verify with the deferred state: the prep rows go to the layer's own buffers (keep() replays the state)
            let gp = if nsnap > 0 { pf.snaps.as_ref().and_then(|sn| sn.gprep[l].as_ref()) } else { None };
            let prep: [Arg; 4] = match gp {
                Some(b) => [Arg::Ptr(b[0].ptr), Arg::Ptr(b[1].ptr), Arg::Ptr(b[2].ptr), Arg::Ptr(b[3].ptr)],
                None => [self.pr("gqn", 0, 0, 4), self.pr("gkn", 0, 0, 4), self.pr("gv", 0, 0, 4), self.pr("gbd", 0, 0, 4)],
            };
            self.plaunch(
                "gdn_prep_m",
                &[self.pr16("gdn_in", 0), Arg::U32(ldg), Arg::U32(conv_ch + vd), Arg::U32(conv_ch + vd + nv), cst, self.wp(&format!("{a}.conv1d.weight"))?, self.wp(&format!("{a}.A_log"))?,
                  self.wp(&format!("{a}.dt_bias"))?, prep[0], prep[1], prep[2], prep[3], Arg::U32(nk), Arg::U32(nv), self.pr("ctl", 0, 0, 4)],
                (nk + nv) * m as u32,
                128,
            )?;
            let (gsnap, csnap) = match (&pf.snaps, nsnap) {
                (Some(sn), n) if n > 0 => (sn.gdn[l].as_ref().map_or(Arg::Ptr(std::ptr::null()), |b| Arg::Ptr(b.ptr)), Arg::Ptr(sn.conv[l].as_ref().unwrap().ptr)),
                _ => (Arg::Ptr(std::ptr::null()), Arg::Ptr(std::ptr::null())),
            };
            if gp.is_some() {
                self.plaunch(
                    "gdn_scan_out_m",
                    &[prep[0], prep[1], prep[2], prep[3], rs, self.pr16("core", 0), Arg::U32(self.ld("core", 2)), Arg::U32(nk), Arg::U32(nv), Arg::U32(m as u32)],
                    nv * 4,
                    128,
                )?;
            } else {
                let base = [prep[0], prep[1], prep[2], prep[3], rs, self.pr16("core", 0), Arg::U32(self.ld("core", 2)), Arg::U32(nk), Arg::U32(nv), Arg::U32(m as u32)];
                if nsnap > 0 {
                    let mut args = base.to_vec();
                    args.extend([gsnap, Arg::U32(nsnap)]);
                    self.plaunch("gdn_scan_snap_m", &args, nv * 4, 128)?;
                } else {
                    self.plaunch("gdn_scan_m", &base, nv * 4, 128)?;
                }
            }
            if nsnap > 0 {
                // snapshots, then the conv-state commit (which may update the start state in place), one launch
                self.plaunch("gdn_conv_snap_state_m", &[self.pr16("gdn_in", 0), Arg::U32(ldg), cst, Arg::U32(conv_ch), self.pr("ctl", 0, 0, 4), csnap, Arg::U32(nsnap), Arg::U32(m as u32)], conv_ch.div_ceil(256), 256)?;
            } else {
                self.plaunch("gdn_conv_state_m", &[self.pr16("gdn_in", 0), Arg::U32(ldg), cst, Arg::U32(conv_ch), self.pr("ctl", 0, 0, 4), Arg::U32(m as u32)], conv_ch.div_ceil(256), 256)?;
            }
            self.plaunch(
                "gdn_gated_norm_m",
                &[self.pr16("core", 0), Arg::U32(self.ld("core", 2)), self.pr("gdn_in", 0, conv_ch as usize, 2), Arg::U32(self.ld("gdn_in", 2)), self.wp(&format!("{a}.norm.weight"))?,
                  self.pr16("gated", 0), Arg::U32(self.ld("gated", 2)), Arg::F32(eps), Arg::U32(nv)],
                nv * m as u32,
                128,
            )?;
            return self.gemm_sk_vs(self.w.ptr(&format!("{a}.out_proj.weight"))?, "gated", h, vd, OUT_SK, m, self.split.as_ref().map_or(0.0, |s| s.out_frac)).map(|_| ());
        }
        if self.batched() {
            // the kernel reads the conv windows from parity pos & 1 and writes them to (pos + M) & 1: with an even
            // M that is the same buffer and a late work-group would read windows another one already advanced, so
            // the last row of an even chunk runs on the per-token kernel
            let mm = if m % 2 == 0 { m - 1 } else { m };
            self.plaunch(
                "gdn_conv_recur_v2_m",
                &[self.pr16("gdn_in", 0), Arg::U32(self.ld("gdn_in", 2)), Arg::U32(conv_ch + vd), Arg::U32(conv_ch + vd + nv), cst, self.wp(&format!("{a}.conv1d.weight"))?,
                  self.wp(&format!("{a}.A_log"))?, self.wp(&format!("{a}.dt_bias"))?, rs, self.pr16("core", 0), Arg::U32(self.ld("core", 2)), Arg::U32(c.linear_num_key_heads), Arg::U32(nv),
                  self.pr("ctl", 0, 0, 4), Arg::U32(mm as u32)],
                nv * 4,
                128,
            )?;
            if mm < m {
                let t = m - 1;
                let g = |o: u32| self.pr("gdn_in", t, o as usize, 2);
                self.launch(
                    "gdn_conv_recur_v2",
                    &[g(0), cst, self.wp(&format!("{a}.conv1d.weight"))?, g(conv_ch + vd), g(conv_ch + vd + nv), self.wp(&format!("{a}.A_log"))?, self.wp(&format!("{a}.dt_bias"))?, rs,
                      self.pr16("core", t), Arg::U32(c.linear_num_key_heads), Arg::U32(nv), self.pr("ctl", t, 0, 4)],
                    nv * 4,
                    128,
                )?;
            }
            self.plaunch(
                "gdn_gated_norm_m",
                &[self.pr16("core", 0), Arg::U32(self.ld("core", 2)), self.pr("gdn_in", 0, conv_ch as usize, 2), Arg::U32(self.ld("gdn_in", 2)), self.wp(&format!("{a}.norm.weight"))?,
                  self.pr16("gated", 0), Arg::U32(self.ld("gated", 2)), Arg::F32(eps), Arg::U32(nv)],
                nv * m as u32,
                128,
            )?;
            return self.gemm_sk_vs(self.w.ptr(&format!("{a}.out_proj.weight"))?, "gated", h, vd, OUT_SK, m, self.split.as_ref().map_or(0.0, |s| s.out_frac)).map(|_| ());
        }
        for t in 0..m {
            let g = |o: u32| self.pr("gdn_in", t, o as usize, 2);
            self.launch(
                "gdn_conv_recur_v2",
                &[g(0), cst, self.wp(&format!("{a}.conv1d.weight"))?, g(conv_ch + vd), g(conv_ch + vd + nv), self.wp(&format!("{a}.A_log"))?, self.wp(&format!("{a}.dt_bias"))?, rs,
                  self.pr16("core", t), Arg::U32(c.linear_num_key_heads), Arg::U32(nv), self.pr("ctl", t, 0, 4)],
                nv * 4,
                128,
            )?;
            self.launch("gdn_gated_norm", &[self.pr16("core", t), g(conv_ch), self.wp(&format!("{a}.norm.weight"))?, self.pr16("gated", t), Arg::F32(eps)], nv, 128)?;
        }
        self.gemm_sk(self.wp(&format!("{a}.out_proj.weight"))?, "gated", h, vd, OUT_SK, m)
    }

    fn attn_m(&self, p: &str, l: usize, rot: u32, eps: f32, m: usize) -> Result<()> {
        let c = &self.m.cfg;
        let a = format!("{p}.self_attn");
        let h = c.hidden_size;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (inh, ihd) = (c.indexer_n_heads, c.indexer_head_dim);
        let (nq, nk) = (2 * nh * hd, nkv * hd);
        let afrac = self.split.as_ref().map_or(0.0, |s| s.gdn_frac);
        self.gemm_vs(self.w.group(&format!("{p}.attn_in"))?, "mixed", "attn_in", nq + 2 * nk + (inh + c.indexer_kv_heads) * ihd, h, m, afrac)?;
        let (kc, vc) = (Arg::Ptr(self.sp(self.kcache[l].as_ref().unwrap())), Arg::Ptr(self.sp(self.vcache[l].as_ref().unwrap())));
        let (ikr, ikc) = (Arg::Ptr(self.sp(self.ikraw[l].as_ref().unwrap())), Arg::Ptr(self.sp(self.ikc[l].as_ref().unwrap())));
        let nb_max = (self.max_ctx as u32 / c.indexer_compress_ratio).div_ceil(16);
        let scale = 1.0f32 / (hd as f32).sqrt();
        if self.in_batch() {
            // continuous batching: every row is its own sequence: its slot's KV / indexer keys, the decode kernels
            // per row (the decode scratch iq / score / pscr reused row after row)
            for t in 0..m {
                let ai = |o: u32| self.pr("attn_in", t, o as usize, 2);
                let ctl = self.pr("ctl", t, 0, 4);
                let (kc, vc) = (Arg::Ptr(self.rsp(self.kcache[l].as_ref().unwrap(), t)), Arg::Ptr(self.rsp(self.vcache[l].as_ref().unwrap(), t)));
                let (ikr, ikc) = (Arg::Ptr(self.rsp(self.ikraw[l].as_ref().unwrap(), t)), Arg::Ptr(self.rsp(self.ikc[l].as_ref().unwrap(), t)));
                let (qo, ga, sel, at) = (self.pr16("qout", t), self.pr16("gate", t), self.pr("sel", t, 0, 4), self.pr16("attn", t));
                self.launch("attn_q_prep", &[ai(0), self.wp(&format!("{a}.q_norm.weight"))?, qo, ga, self.pr16("cs", t), self.pr16("sn", t), Arg::U32(hd), Arg::U32(rot), Arg::F32(eps)], nh, hd)?;
                self.launch("attn_kv_prep", &[ai(nq), ai(nq + nk), self.wp(&format!("{a}.k_norm.weight"))?, kc, vc, self.pr16("cs", t), self.pr16("sn", t), Arg::U32(hd), Arg::U32(rot), Arg::U32(nkv), Arg::F32(eps), ctl], nkv, hd)?;
                self.launch(
                    "idx_prep",
                    &[ai(nq + 2 * nk), self.wp(&format!("{a}.indexer.q_layernorm.weight"))?, self.wp(&format!("{a}.indexer.k_layernorm.weight"))?, self.p("iq"), ikr, ikc,
                      self.pr16("cs", t), self.pr16("sn", t), self.pr16("csb", t), self.pr16("snb", t), Arg::U32(inh), Arg::U32(rot), Arg::U32(c.indexer_compress_ratio), Arg::F32(eps), ctl],
                    inh + 1,
                    ihd,
                )?;
                self.launch("idx_score", &[self.p("iq"), ikc, self.p("score"), Arg::U32(inh), Arg::U32(c.indexer_compress_ratio), ctl], nb_max.max(1), 256)?;
                self.launch(idx_select_name(), &[self.p("score"), sel, Arg::U32(c.indexer_compress_ratio), Arg::U32(c.indexer_budget), self.p("score_scr"), ctl], 1, 256)?;
                self.launch("attn_decode", &[qo, kc, vc, sel, self.p("pscr"), ga, at, Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), ctl], nh, 256)?;
                self.launch("attn_pv", &[vc, sel, self.p("pscr"), ga, at, Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), ctl], nh * hd / 64, 64)?;
            }
            return self.gemm_sk_vs(self.w.ptr(&format!("{a}.o_proj.weight"))?, "attn", h, nh * hd, OUT_SK, m, self.split.as_ref().map_or(0.0, |s| s.out_frac)).map(|_| ());
        }
        let bat = self.batched();
        if bat && std::env::var("Q4_PF_ATTN_TOK").map_or(true, |v| v != "1") {
            let lda = self.ld("attn_in", 2);
            let ctl0 = self.pr("ctl", 0, 0, 4);
            self.plaunch(
                "attn_q_prep_m",
                &[self.pr16("attn_in", 0), Arg::U32(lda), self.wp(&format!("{a}.q_norm.weight"))?, self.pr16("qout", 0), Arg::U32(self.ld("qout", 2)), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)),
                  self.pr16("cs", 0), self.pr16("sn", 0), Arg::U32(self.ld("cs", 2)), Arg::U32(hd), Arg::U32(rot), Arg::F32(eps), Arg::U32(nh)],
                nh * m as u32,
                hd,
            )?;
            self.plaunch(
                "attn_kv_prep_m",
                &[self.pr16("attn_in", 0), Arg::U32(lda), Arg::U32(nq), Arg::U32(nq + nk), self.wp(&format!("{a}.k_norm.weight"))?, kc, vc, self.pr16("cs", 0), self.pr16("sn", 0), Arg::U32(self.ld("cs", 2)),
                  Arg::U32(hd), Arg::U32(rot), Arg::U32(nkv), Arg::F32(eps), ctl0],
                nkv * m as u32,
                hd,
            )?;
            self.plaunch(
                "idx_prep_m",
                &[self.pr16("attn_in", 0), Arg::U32(lda), Arg::U32(nq + 2 * nk), self.wp(&format!("{a}.indexer.q_layernorm.weight"))?, self.pr16("iq", 0), Arg::U32(self.ld("iq", 2)), ikr,
                  self.pr16("cs", 0), self.pr16("sn", 0), Arg::U32(self.ld("cs", 2)), Arg::U32(inh), Arg::U32(rot), Arg::F32(eps), ctl0],
                (inh + 1) * m as u32,
                ihd,
            )?;
            self.plaunch(
                "idx_compress_m",
                &[ikr, ikc, self.wp(&format!("{a}.indexer.k_layernorm.weight"))?, self.pr16("csb", 0), self.pr16("snb", 0), Arg::U32(self.ld("csb", 2)), Arg::U32(c.indexer_compress_ratio), Arg::U32(rot),
                  Arg::F32(eps), ctl0],
                m as u32,
                ihd,
            )?;
            // score groups for the chunk's last position (earlier rows exit past their own block count)
            // a recorded verify list has a fixed grid: the context's block groups (rows past theirs exit)
            let nbg = if self.verify_mode.get() {
                (self.grid_ctx.get() as u32 / c.indexer_compress_ratio).div_ceil(16).max(1)
            } else {
                ((self.pos + m as u32) / c.indexer_compress_ratio).div_ceil(16).max(1)
            };
            if !self.verify_mode.get() && m > 8 && self.dpas() && std::env::var("Q4_IDX_DPAS").map_or(true, |v| v != "0") {
                // prefill chunks on DPAS (8 tokens x 16 blocks per sub-group, 256 blocks per work-group)
                let nbg2 = ((self.pos + m as u32) / c.indexer_compress_ratio).div_ceil(256).max(1);
                self.plaunch(
                    "idx_score_dpas_m",
                    &[self.pr16("iq", 0), Arg::U32(self.ld("iq", 2)), ikc, self.pr("score", 0, 0, 4), Arg::U32(self.ld("score", 4)), Arg::U32(inh), Arg::U32(c.indexer_compress_ratio), ctl0, Arg::U32(nbg2), Arg::U32(m as u32)],
                    nbg2 * (m as u32).div_ceil(8),
                    256,
                )?;
            } else {
            self.plaunch(
                "idx_score_m",
                &[self.pr16("iq", 0), Arg::U32(self.ld("iq", 2)), ikc, self.pr("score", 0, 0, 4), Arg::U32(self.ld("score", 4)), Arg::U32(inh), Arg::U32(c.indexer_compress_ratio), ctl0, Arg::U32(nbg)],
                nbg * m as u32,
                256,
            )?;
            }
            self.plaunch(
                "idx_select_v2_m",
                &[self.pr("score", 0, 0, 4), Arg::U32(self.ld("score", 4)), self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), Arg::U32(c.indexer_compress_ratio), Arg::U32(c.indexer_budget), ctl0],
                m as u32,
                256,
            )?;
            // attn_prefill_dpas is built for head_dim 256 (registers-only accumulators)
            if self.dpas() && nh / nkv == 8 && hd == 256 {
                self.plaunch(
                    "attn_prefill_dpas",
                    &[self.pr16("qout", 0), Arg::U32(self.ld("qout", 2)), kc, vc, self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), self.pr("pscr", 0, 0, 4), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)),
                      self.pr16("attn", 0), Arg::U32(self.ld("attn", 2)), Arg::U32(hd), Arg::U32(nkv), Arg::F32(scale), ctl0, Arg::U32(nh)],
                    nkv * m as u32,
                    16,
                )?;
            } else {
            self.plaunch(
                "attn_decode_m",
                &[self.pr16("qout", 0), Arg::U32(self.ld("qout", 2)), kc, vc, self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), self.pr("pscr", 0, 0, 4), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)),
                  self.pr16("attn", 0), Arg::U32(self.ld("attn", 2)), Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), ctl0, Arg::U32(nh)],
                nh * m as u32,
                256,
            )?;
            self.plaunch(
                "attn_pv_m",
                &[vc, self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), self.pr("pscr", 0, 0, 4), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)), self.pr16("attn", 0), Arg::U32(self.ld("attn", 2)),
                  Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), ctl0, Arg::U32(nh)],
                nh * m as u32 * hd / 64,
                64,
            )?;
            }
            return self.gemm_sk_vs(self.w.ptr(&format!("{a}.o_proj.weight"))?, "attn", h, nh * hd, OUT_SK, m, self.split.as_ref().map_or(0.0, |s| s.out_frac)).map(|_| ());
        }
        for t in 0..m {
            let ai = |o: u32| self.pr("attn_in", t, o as usize, 2);
            let ctl = self.pr("ctl", t, 0, 4);
            let (qo, ga, sel) = if bat { (self.pr16("qout", t), self.pr16("gate", t), self.pr("sel", t, 0, 4)) } else { (self.p("qout"), self.p("gate"), self.p("sel")) };
            self.launch("attn_q_prep", &[ai(0), self.wp(&format!("{a}.q_norm.weight"))?, qo, ga, self.pr16("cs", t), self.pr16("sn", t), Arg::U32(hd), Arg::U32(rot), Arg::F32(eps)], nh, hd)?;
            self.launch("attn_kv_prep", &[ai(nq), ai(nq + nk), self.wp(&format!("{a}.k_norm.weight"))?, kc, vc, self.pr16("cs", t), self.pr16("sn", t), Arg::U32(hd), Arg::U32(rot), Arg::U32(nkv), Arg::F32(eps), ctl], nkv, hd)?;
            self.launch(
                "idx_prep",
                &[ai(nq + 2 * nk), self.wp(&format!("{a}.indexer.q_layernorm.weight"))?, self.wp(&format!("{a}.indexer.k_layernorm.weight"))?, self.p("iq"), ikr, ikc,
                  self.pr16("cs", t), self.pr16("sn", t), self.pr16("csb", t), self.pr16("snb", t), Arg::U32(inh), Arg::U32(rot), Arg::U32(c.indexer_compress_ratio), Arg::F32(eps), ctl],
                inh + 1,
                ihd,
            )?;
            self.launch("idx_score", &[self.p("iq"), ikc, self.p("score"), Arg::U32(inh), Arg::U32(c.indexer_compress_ratio), ctl], nb_max.max(1), 256)?;
            self.launch(idx_select_name(), &[self.p("score"), sel, Arg::U32(c.indexer_compress_ratio), Arg::U32(c.indexer_budget), self.p("score_scr"), ctl], 1, 256)?;
            if bat {
                continue;
            }
            self.launch("attn_decode", &[self.p("qout"), kc, vc, self.p("sel"), self.p("pscr"), self.p("gate"), self.pr16("attn", t), Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), ctl], nh, 256)?;
        }
        if bat {
            self.plaunch(
                "attn_decode_m",
                &[self.pr16("qout", 0), Arg::U32(self.ld("qout", 2)), kc, vc, self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), self.pr("pscr", 0, 0, 4), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)),
                  self.pr16("attn", 0), Arg::U32(self.ld("attn", 2)), Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), Arg::F32(scale), self.pr("ctl", 0, 0, 4), Arg::U32(nh)],
                nh * m as u32,
                256,
            )?;
            self.plaunch(
                "attn_pv_m",
                &[vc, self.pr("sel", 0, 0, 4), Arg::U32(self.ld("sel", 4)), self.pr("pscr", 0, 0, 4), self.pr16("gate", 0), Arg::U32(self.ld("gate", 2)), self.pr16("attn", 0), Arg::U32(self.ld("attn", 2)),
                  Arg::U32(hd), Arg::U32(nkv), Arg::U32(nh / nkv), self.pr("ctl", 0, 0, 4), Arg::U32(nh)],
                nh * m as u32 * hd / 64,
                64,
            )?;
        }
        self.gemm_sk(self.wp(&format!("{a}.o_proj.weight"))?, "attn", h, nh * hd, OUT_SK, m)
    }

    fn moe_m(&self, p: &str, l: usize, next: Option<&str>, m: usize) -> Result<()> {
        use crate::weights::ExpertFmt;
        let fmt = self.w.experts[l].fmt;
        anyhow::ensure!(fmt == ExpertFmt::Mxfp8 || std::env::var("Q4_PF_MOE_TOK").map_or(true, |v| v != "1"), "Q4_PF_MOE_TOK=1 (per-token MXFP8 decode kernels) with {fmt:?} experts");
        let c = &self.m.cfg;
        let mlp = format!("{p}.mlp");
        let (h, hc) = (c.hidden_size, c.hc_count);
        let eps = c.rms_norm_eps as f32;
        let (ne, k, mi, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        // router || shared gate || shared gate || shared up for the chunk, then the shared expert on the chunk; with
        // the verify split the CPU computes the whole shared expert while the GPU runs the routed experts
        let sh_ev = if self.vsplit_on() && self.split.as_ref().is_some_and(|s| s.shared_cpu) {
            let pf = self.prefill.as_ref().unwrap();
            let wgu = unsafe { (self.w.group(&format!("{p}.moe_in"))? as *const u16).add(((ne + 1) * h) as usize) };
            let job = VJob::Shared { wgu, wdn: self.w.ptr(&format!("{mlp}.shared_expert.down_proj.weight"))? as *const u16, x: pf.bufs["mixed"].0.ptr as *const u16, ldx: pf.bufs["mixed"].1 / 2,
                                     out: pf.bufs["sh_out"].0.ptr as *mut u16, ldo: pf.bufs["sh_out"].1 / 2, m };
            let ev = self.vpoint(job).unwrap();
            self.x_ready(ev.0)?;
            self.gemm(self.gp(&format!("{p}.moe_in"))?, "mixed", "moe_in", ne + 1, h, m)?;
            Some(ev)
        } else {
            self.gemm(self.gp(&format!("{p}.moe_in"))?, "mixed", "moe_in", ne + 1 + 2 * si, h, m)?;
            None
        };
        if sh_ev.is_some() {
        } else if self.batched() {
            self.plaunch(
                "silu_mul_m",
                &[self.pr("moe_in", 0, (ne + 1) as usize, 2), self.pr("moe_in", 0, (ne + 1 + si) as usize, 2), Arg::U32(self.ld("moe_in", 2)), self.pr16("sh_h", 0), Arg::U32(self.ld("sh_h", 2)), Arg::U32(si), Arg::U32(m as u32)],
                (si * m as u32).div_ceil(256),
                256,
            )?;
        } else {
            for t in 0..m {
                self.launch("silu_mul", &[self.pr("moe_in", t, (ne + 1) as usize, 2), self.pr("moe_in", t, (ne + 1 + si) as usize, 2), self.pr16("sh_h", t), Arg::U32(si)], si.div_ceil(256), 256)?;
            }
        }
        if sh_ev.is_none() {
            self.gemm(self.wp(&format!("{mlp}.shared_expert.down_proj.weight"))?, "sh_h", "sh_out", h, si, m)?;
        }
        let x = self.w.experts[l];
        let (gu, gus, dn, dns) = (Arg::Ptr(self.w.at(&x.gate_up)), Arg::Ptr(self.w.at(&x.gate_up_scale)), Arg::Ptr(self.w.at(&x.down)), Arg::Ptr(self.w.at(&x.down_scale)));
        let wnext = match next {
            Some(q) => self.wp(&format!("{q}.hc_norm.weight"))?,
            None => Arg::Ptr(std::ptr::null()),
        };
        const RPS: u32 = 4;
        if std::env::var("Q4_PF_MOE_TOK").map_or(true, |v| v != "1") {
            // route every row, group the pairs by expert, one pass per expert over its pairs
            if self.batched() {
                self.plaunch("moe_route_v2_m", &[self.pr16("moe_in", 0), Arg::U32(self.ld("moe_in", 2)), self.pr("ids", 0, 0, 4), self.pr("wts", 0, 0, 2), Arg::U32(k), self.p("nanf"), Arg::U32(l as u32)], m as u32, ne)?;
            } else {
                for t in 0..m {
                    self.launch("moe_route_v2", &[self.pr16("moe_in", t), self.pr("ids", t, 0, 4), self.pr("wts", t, 0, 2), Arg::U32(ne), Arg::U32(k), self.p("nanf"), Arg::U32(l as u32 | (t as u32) << 8)], 1, ne)?;
                }
            }
            // <= 4 rows (verify, MTP catch-up): only the active experts, scalar accumulators (Q4_MOE_G4=0 off)
            let g4 = !self.dpas() && m <= 8 && std::env::var("Q4_MOE_G4").map_or(true, |v| v != "0");
            if g4 || std::env::var("Q4_GROUP_PAR1").is_ok_and(|v| v == "1") {
                self.plaunch(if g4 { "moe_group_act" } else { "moe_group_par" }, &[self.pr("ids", 0, 0, 4), Arg::U32(m as u32 * k), Arg::U32(ne), self.pr("eoff", 0, 0, 4), self.pr("elist", 0, 0, 4)], 1, if g4 { ne.next_power_of_two() } else { 256 })?;
            } else {
                // moe_group_par's result from three parallel steps (Q4_GROUP_PAR1=1: the one-work-group kernel)
                let n = m as u32 * k;
                let nb = n.div_ceil(256);
                self.plaunch("moe_group_cnt", &[self.pr("ids", 0, 0, 4), Arg::U32(n), Arg::U32(ne), self.pr("gcnt", 0, 0, 4)], nb, 256)?;
                self.plaunch("moe_group_off", &[self.pr("gcnt", 0, 0, 4), Arg::U32(nb), Arg::U32(ne), self.pr("eoff", 0, 0, 4)], 1, ne)?;
                self.plaunch("moe_group_put", &[self.pr("ids", 0, 0, 4), Arg::U32(n), Arg::U32(ne), self.pr("gcnt", 0, 0, 4), self.pr("elist", 0, 0, 4)], nb, 256)?;
            }
            let ldx = self.prefill.as_ref().unwrap().bufs["mixed"].1 / 2;
            if self.dpas() {
                let n = m as u32 * k;
                let maxt = n.div_ceil(64) + ne;
                self.plaunch("moe_tiles", &[self.pr("eoff", 0, 0, 4), Arg::U32(ne), self.pr("tiles", 0, 0, 16), self.pr("ntiles", 0, 0, 4)], 1, 1)?;
                self.plaunch(
                    "moe_scatter_m",
                    &[self.pr16("mixed", 0), Arg::U32(ldx as u32), self.pr("elist", 0, 0, 4), Arg::U32(k), self.pr16("xs", 0), Arg::U32(h), Arg::U32(n)],
                    (n * h).div_ceil(256),
                    256,
                )?;
                let v3 = std::env::var("Q4_PF_MOE3").map_or(true, |v| v != "0");
                if let ExpertFmt::Gptq4 { .. } = fmt {
                    // int4: gate||up rows (fp32, per-group scaled) -> SwiGLU -> down
                    self.plaunch(
                        "moe_gu_dpas_i4",
                        &[gu, gus, self.pr("tiles", 0, 0, 16), self.pr("ntiles", 0, 0, 4), self.pr16("xs", 0), self.pr("guf", 0, 0, 4), Arg::U32(mi), Arg::U32(h)],
                        (2 * mi / 64) * maxt,
                        64,
                    )?;
                    self.plaunch("moe_act_f32", &[self.pr("guf", 0, 0, 4), self.pr16("hs", 0), Arg::U32(mi), Arg::U32(n)], (mi * n).div_ceil(256), 256)?;
                } else {
                self.plaunch(
                    match fmt { ExpertFmt::Bf16 => "moe_gate_up_dpas_bf", _ if v3 => "moe_gate_up_dpas3", _ => "moe_gate_up_dpas" },
                    &[gu, gus, self.pr("tiles", 0, 0, 16), self.pr("ntiles", 0, 0, 4), self.pr16("xs", 0), self.pr16("hs", 0), Arg::U32(mi), Arg::U32(h)],
                    (mi / 64) * maxt,
                    64,
                )?;
                }
                self.plaunch(
                    match fmt { ExpertFmt::Gptq4 { .. } => "moe_down_dpas_i4", ExpertFmt::Bf16 => "moe_down_dpas_bf", _ if v3 => "moe_down_dpas3", _ => "moe_down_dpas" },
                    &[dn, dns, self.pr("tiles", 0, 0, 16), self.pr("ntiles", 0, 0, 4), self.pr("elist", 0, 0, 4), self.pr16("hs", 0), self.pr("wts", 0, 0, 2), self.pr16("y", 0), Arg::U32(h), Arg::U32(mi)],
                    (h / 64) * maxt,
                    64,
                )?;
            } else if g4 {
                let na = (m as u32 * k).min(ne);
                self.plaunch(
                    match (fmt, m > 4) {
                        (ExpertFmt::Mxfp8, false) => "moe_gate_up_g4",
                        (ExpertFmt::Mxfp8, true) => "moe_gate_up_g8",
                        (ExpertFmt::Gptq4 { .. }, false) => "moe_gate_up_g4_i4",
                        (ExpertFmt::Gptq4 { .. }, true) => "moe_gate_up_g8_i4",
                        (ExpertFmt::Bf16, false) => "moe_gate_up_g4_bf",
                        (ExpertFmt::Bf16, true) => "moe_gate_up_g8_bf",
                    },
                    &[gu, gus, self.pr("eoff", 0, 0, 4), self.pr("elist", 0, 0, 4), Arg::U32(k), self.pr16("mixed", 0), Arg::U32(ldx as u32), self.pr16("hh", 0), Arg::U32(mi), Arg::U32(h), Arg::U32(ne)],
                    (na * mi).div_ceil(16),
                    256,
                )?;
                self.plaunch(
                    match (fmt, m > 4) {
                        (ExpertFmt::Mxfp8, false) => "moe_down_g4",
                        (ExpertFmt::Mxfp8, true) => "moe_down_g8",
                        (ExpertFmt::Gptq4 { .. }, false) => "moe_down_g4_i4",
                        (ExpertFmt::Gptq4 { .. }, true) => "moe_down_g8_i4",
                        (ExpertFmt::Bf16, false) => "moe_down_g4_bf",
                        (ExpertFmt::Bf16, true) => "moe_down_g8_bf",
                    },
                    &[dn, dns, self.pr("eoff", 0, 0, 4), self.pr("elist", 0, 0, 4), self.pr16("hh", 0), self.pr("wts", 0, 0, 2), self.pr16("y", 0), Arg::U32(h), Arg::U32(mi), Arg::U32(RPS), Arg::U32(ne)],
                    (na * h / RPS).div_ceil(16),
                    256,
                )?;
            } else {
            anyhow::ensure!(fmt == ExpertFmt::Mxfp8, "scalar chunk experts (Q4_PF_DPAS=0, > 8 rows) for {fmt:?}: not supported");
            self.plaunch(
                "moe_gate_up_g",
                &[gu, gus, self.pr("eoff", 0, 0, 4), self.pr("elist", 0, 0, 4), Arg::U32(k), self.pr16("mixed", 0), Arg::U32(ldx as u32), self.pr16("hh", 0), Arg::U32(mi), Arg::U32(h), Arg::U32(ne)],
                (ne * mi).div_ceil(16),
                256,
            )?;
            self.plaunch(
                "moe_down_g",
                &[dn, dns, self.pr("eoff", 0, 0, 4), self.pr("elist", 0, 0, 4), self.pr16("hh", 0), self.pr("wts", 0, 0, 2), self.pr16("y", 0), Arg::U32(h), Arg::U32(mi), Arg::U32(RPS), Arg::U32(ne)],
                (ne * h / RPS).div_ceil(16),
                256,
            )?;
            }
            if let Some((_, ec)) = sh_ev {
                self.target().wait_events(&[ec])?;
            }
            if self.batched() && std::env::var("Q4_PF_INJ_FUSED").map_or(true, |v| v != "1") {
                self.plaunch(
                    "moe_combine_m",
                    &[self.pr16("y", 0), Arg::U32(self.ld("y", 2)), self.pr("ids", 0, 0, 4), Arg::U32(k), self.pr16("sh_out", 0), Arg::U32(self.ld("sh_out", 2)), self.pr("moe_in", 0, ne as usize, 2),
                      Arg::U32(self.ld("moe_in", 2)), Arg::U32(k), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), Arg::U32(h), Arg::U32(m as u32)],
                    (h * m as u32).div_ceil(256),
                    256,
                )?;
                return self.plaunch(
                    "hc_inject_o_m",
                    &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), self.pr16("o", 0), Arg::U32(self.ld("o", 2)), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)), wnext, self.pr16("n", 0),
                      Arg::U32(self.ld("n", 2)), Arg::U32(h), Arg::F32(eps), Arg::U32(hc)],
                    hc * m as u32,
                    512,
                );
            }
            if self.batched() {
                return self.plaunch(
                    "hc_inject_norm_moe_m",
                    &[self.pr16("R", 0), Arg::U32(self.ld("R", 2)), self.pr16("y", 0), Arg::U32(self.ld("y", 2)), self.pr("ids", 0, 0, 4), Arg::U32(k), self.pr16("sh_out", 0), Arg::U32(self.ld("sh_out", 2)),
                      self.pr("moe_in", 0, ne as usize, 2), Arg::U32(self.ld("moe_in", 2)), Arg::U32(k), self.pr16("inj", 0), Arg::U32(self.ld("inj", 2)), wnext, self.pr16("n", 0), Arg::U32(self.ld("n", 2)),
                      Arg::U32(h), Arg::F32(eps), Arg::U32(hc)],
                    hc * m as u32,
                    512,
                );
            }
            for t in 0..m {
                self.launch(
                    "hc_inject_norm_moe",
                    &[self.pr16("R", t), self.pr16("y", t), self.pr("ids", t, 0, 4), self.pr16("sh_out", t), self.pr("moe_in", t, ne as usize, 2), Arg::U32(k), self.pr16("inj", t), wnext, self.pr16("n", t),
                      Arg::U32(h), Arg::F32(eps)],
                    hc,
                    512,
                )?;
            }
            return Ok(());
        }
        for t in 0..m {
            self.launch("moe_route_v2", &[self.pr16("moe_in", t), self.p("ids"), self.p("wts"), Arg::U32(ne), Arg::U32(k), self.p("nanf"), Arg::U32(l as u32 | (t as u32) << 8)], 1, ne)?;
            self.launch("moe_gate_up_act", &[gu, gus, self.p("ids"), self.pr16("mixed", t), self.p("hh"), Arg::U32(mi), Arg::U32(h), Arg::U32(k), Arg::U32(mi)], (k * mi).div_ceil(16), 256)?;
            self.launch("moe_down_h", &[dn, dns, self.p("ids"), self.p("hh"), self.p("wts"), self.p("ydown"), Arg::U32(h), Arg::U32(mi), Arg::U32(k), Arg::U32(RPS), Arg::U32(h)], (k * h / RPS).div_ceil(16), 256)?;
            self.launch(
                "hc_inject_norm_moe",
                &[self.pr16("R", t), self.p("ydown"), self.p("ids"), self.pr16("sh_out", t), self.pr("moe_in", t, ne as usize, 2), Arg::U32(k), self.pr16("inj", t), wnext, self.pr16("n", t),
                  Arg::U32(h), Arg::F32(eps)],
                hc,
                512,
            )?;
        }
        Ok(())
    }

    /// rmsnorm of every chunk row (groups of `group`, `gpr` per row).
    fn rmsnorm_m(&self, x: &str, w: Arg, y: &str, group: u32, gpr: u32, m: usize) -> Result<()> {
        let eps = self.m.cfg.rms_norm_eps as f32;
        self.plaunch(
            "rmsnorm_m",
            &[self.pr16(x, 0), Arg::U32(self.ld(x, 2)), w, self.pr16(y, 0), Arg::U32(self.ld(y, 2)), Arg::U32(group), Arg::U32(gpr), Arg::F32(eps), Arg::U32(0)],
            gpr * m as u32,
            256,
        )
    }

    /// The PLE layer for the whole chunk (same per-token arithmetic as ple_tok; projections as GEMMs).
    fn ple_m(&self, p: &str, m: usize) -> Result<()> {
        let c = &self.m.cfg;
        let q = format!("{p}.ple");
        let (h, hc, pe) = (c.hidden_size, c.hc_count, c.ple_embed_dim);
        let width = pe / 16;
        self.plaunch(
            if self.w.ngram_bf16 { "ple_gather_m_bf16" } else { "ple_gather_m" },
            &[if self.w.ple_map.is_some() { self.pr("ple_stage", 0, 0, 1) } else { Arg::Ptr(self.w.at(&self.w.ngram)) },
              if self.w.ple_map.is_some() { self.pr("ple_stage_s", 0, 0, 1) } else { Arg::Ptr(self.w.at(&self.w.ngram_scale)) },
              if self.w.ple_map.is_some() { self.pr("ple_ids", 0, 0, 8) } else { self.pr("ple_rows", 0, 0, 8) }, Arg::U32(self.ld("ple_rows", 8)), self.pr16("ple_emb", 0), Arg::U32(self.ld("ple_emb", 2)),
              Arg::U32(width), Arg::U32(m as u32)],
            (pe * m as u32).div_ceil(256),
            256,
        )?;
        self.gemm(self.wp(&format!("{q}.key_proj.weight"))?, "ple_emb", "ple_key", hc * h, pe, m)?;
        self.rmsnorm_m("ple_key", self.wp(&format!("{q}.norm_key.weight"))?, "ple_keyn", h, hc, m)?;
        self.gemm(self.wp(&format!("{q}.value_proj.weight"))?, "ple_emb", "ple_val", h, pe, m)?;
        self.rmsnorm_m("R", self.wp(&format!("{q}.norm_query.weight"))?, "ple_qn", h, hc, m)?;
        self.plaunch(
            "ple_gate_m",
            &[self.pr16("ple_keyn", 0), Arg::U32(self.ld("ple_keyn", 2)), self.pr16("ple_qn", 0), Arg::U32(self.ld("ple_qn", 2)), self.pr16("ple_val", 0), Arg::U32(self.ld("ple_val", 2)),
              self.pr16("ple_gated", 0), Arg::U32(self.ld("ple_gated", 2)), Arg::U32(h), Arg::U32(hc)],
            hc * m as u32,
            256,
        )?;
        self.rmsnorm_m("ple_gated", self.wp(&format!("{q}.norm_conv.weight"))?, "ple_normed", h, hc, m)?;
        if self.in_batch() {
            // continuous batching: each row's conv over its own slot's history ring (advanced by the kernel)
            for t in 0..m {
                self.launch(
                    "ple_conv",
                    &[self.pr16("ple_normed", t), self.pr16("ple_gated", t), Arg::Ptr(self.rsp(&self.ple_hist, t)), self.wp(&format!("{q}.conv1d.weight"))?, self.pr16("R", t), Arg::U32(hc * h)],
                    (hc * h).div_ceil(256),
                    256,
                )?;
            }
            return Ok(());
        }
        self.plaunch(
            "ple_conv_m",
            &[self.pr16("ple_normed", 0), Arg::U32(self.ld("ple_normed", 2)), self.pr16("ple_gated", 0), Arg::U32(self.ld("ple_gated", 2)), Arg::Ptr(self.sp(&self.ple_hist)),
              self.wp(&format!("{q}.conv1d.weight"))?, self.pr16("R", 0), Arg::U32(self.ld("R", 2)), Arg::U32(hc * h), Arg::U32(m as u32)],
            (hc * h * m as u32).div_ceil(256),
            256,
        )?;
        let pf = self.prefill.as_ref().unwrap();
        let nsnap = pf.nsnap.get();
        if let (Some(sn), true) = (&pf.snaps, nsnap > 0) {
            self.plaunch("ple_snap_m", &[self.pr16("ple_normed", 0), Arg::U32(self.ld("ple_normed", 2)), Arg::Ptr(self.sp(&self.ple_hist)), Arg::U32(hc * h), Arg::Ptr(sn.ple.ptr), Arg::U32(nsnap)], (hc * h * nsnap).div_ceil(256), 256)?;
        }
        self.plaunch("ple_hist_m", &[self.pr16("ple_normed", 0), Arg::U32(self.ld("ple_normed", 2)), Arg::Ptr(self.sp(&self.ple_hist)), Arg::U32(hc * h), Arg::U32(m as u32)], (hc * h).div_ceil(256), 256)
    }

    /// PLE for token t on the decode PLE scratch (R and the n-gram rows from the chunk buffers).
    fn ple_tok(&self, p: &str, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let q = format!("{p}.ple");
        let (h, hc, pe) = (c.hidden_size, c.hc_count, c.ple_embed_dim);
        let width = pe / 16;
        let (tab, tsc, rows) = if self.w.ple_map.is_some() {
            (self.pr("ple_stage", t, 0, 1), self.pr("ple_stage_s", t, 0, 1), self.pr("ple_ids", 0, 0, 8))
        } else {
            (Arg::Ptr(self.w.at(&self.w.ngram)), Arg::Ptr(self.w.at(&self.w.ngram_scale)), self.pr("ple_rows", t, 0, 8))
        };
        self.launch(if self.w.ngram_bf16 { "ple_gather_bf16" } else { "ple_gather" }, &[tab, tsc, rows, self.p("ple_emb"), Arg::U32(width)], pe.div_ceil(256), 256)?;
        self.gemv(self.wp(&format!("{q}.key_proj.weight"))?, self.p("ple_emb"), self.p("ple_key"), hc * h, pe)?;
        self.rmsnorm(self.p("ple_key"), self.wp(&format!("{q}.norm_key.weight"))?, self.p("ple_keyn"), hc, h, false)?;
        self.gemv(self.wp(&format!("{q}.value_proj.weight"))?, self.p("ple_emb"), self.p("ple_val"), h, pe)?;
        self.rmsnorm(self.pr16("R", t), self.wp(&format!("{q}.norm_query.weight"))?, self.p("ple_qn"), hc, h, false)?;
        self.launch("ple_gate", &[self.p("ple_keyn"), self.p("ple_qn"), self.p("ple_val"), self.p("ple_gated"), Arg::U32(h)], hc, 256)?;
        self.rmsnorm(self.p("ple_gated"), self.wp(&format!("{q}.norm_conv.weight"))?, self.p("ple_normed"), hc, h, false)?;
        self.launch("ple_conv", &[self.p("ple_normed"), self.p("ple_gated"), Arg::Ptr(self.sp(&self.ple_hist)), self.wp(&format!("{q}.conv1d.weight"))?, self.pr16("R", t), Arg::U32(hc * h)], (hc * h).div_ceil(256), 256)
    }
}

/// Mapped PLE table: row t's 16 table rows into the staging buffers (row t at t * 16 + h) and their ids.
fn stage_ple_rows(pm: &crate::weights::PleMap, pf: &mut Prefill<'_>, t: usize, rows: &[u64; 16]) {
    let d = pf.bufs["ple_stage"].0.ptr as *mut u8;
    let sc = pf.bufs["ple_stage_s"].0.ptr as *mut u8;
    for (h, &r) in rows.iter().enumerate() {
        let k = t * 16 + h;
        pm.copy_row(r, unsafe { d.add(k * pm.row_bytes) }, unsafe { sc.add(k * pm.scale_bytes) });
    }
    let (b, stride) = pf.bufs.get_mut("ple_ids").unwrap();
    let x = b.as_slice_mut::<u64>();
    let o = t * *stride / 8;
    for h in 0..16 {
        x[o + h] = (t * 16 + h) as u64;
    }
}
