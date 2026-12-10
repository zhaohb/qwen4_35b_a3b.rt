//! MoE expert offload (Q4_OFFLOAD=1, int4 experts only): the routed experts live in an expert file; the
//! GPU reads them through per-layer expert tables of record addresses, filled by the host per layer.
//!
//! - [`store`]: the expert file (one record per expert) and the heat file (use counts: the T0 ranking);
//! - [`cache`]: T0 (the most used share of each layer, resident), T1 (a slot cache) and the tables;
//! - [`io`]: unbuffered reads on a thread pool;
//! - [`predict`]: early routing on the CPU (the next layer's likely experts).
//!
//! Decode: after each layer's router the replayed list signals `ready[l]` (barrier) and waits for `done[l]`; the host
//! reads the k selected ids, makes them resident (misses read in parallel; prefetched ones usually already in) and
//! writes their table entries, then signals. Then it predicts layers l + 1's and l + 2's experts from layer l's MoE
//! input and starts reading the missing ones while the GPU runs on (behind the misses). Verify / batch lists (a few
//! rows) do the same with every row's input. No earlier layer predicts a step's first layers (nor the MTP layer):
//! for them a memo keeps the experts each token selected there last time, and the step's tokens (the next token, a
//! verify's drafts, a batch's rows) are prefetched from it when the step starts ([`Offload::begin_step`]), before
//! the GPU reaches those layers (Q4_EXPERT_TOKEN_MEMO=0: off). Chunks: the host syncs after the layer's routing and
//! makes every expert of the chunk resident. Only addresses change: the outputs equal the all-resident run bit for bit.

pub mod budget;
mod cache;
mod io;
mod predict;
mod store;

pub use io::open_unbuffered;
pub use store::{expert_file, expert_file_ov, rec_bytes, rec_bytes_asym};

use anyhow::{Result, bail};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::time::Duration;
use ze::{Buf, Gpu};

/// The expert file and the layer shape, from the loader.
pub struct OffloadSrc {
    pub path: PathBuf,
    /// Layers with int4 experts in the expert file (0 .. nl): the backbone's nt, then the MTP layer when the
    /// checkpoint has one (index nt, loaded or not); experts per layer.
    pub nl: usize,
    pub nt: usize,
    pub ne: usize,
    /// GPTQ group and record bytes.
    pub group: usize,
    pub rec: usize,
    /// Record checksums (store::sum64), checked on every read unless Q4_EXPERT_VERIFY=0.
    pub sums: std::sync::Arc<Vec<u64>>,
    /// Asymmetric int4 records (OpenVINO): zero points after the scales ([`store::rec_bytes_asym`]); the expert
    /// kernels come from the ZP builds.
    pub asym: bool,
}

/// A read stuck this long means a dead disk or driver: fail the step.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

pub use cache::Stats;

/// What a monitor shows (published by the engine about twice a second; read by other threads, e.g. the server's
/// /v1/metrics handlers).
#[derive(Clone, Default)]
pub struct Snapshot {
    pub layers: usize,
    pub experts: usize,
    pub stats: Stats,
    /// Per layer: uses from T0, T1, prefetched slots, reads at the handoff.
    pub layer_stats: Vec<[u64; 4]>,
    /// Uses per (layer, expert) since the start.
    pub counts: Vec<u64>,
    /// Where every expert is: 0 T0, 1 T1, 2 the expert file.
    pub tiers: Vec<u8>,
    pub t0_per_layer: usize,
    pub t0_bytes: u64,
    pub t1_slots: usize,
    pub t1_used: usize,
    pub t1_bytes: u64,
    pub budget: u64,
    pub allocated: u64,
    pub heat_ranked: bool,
}

/// Seconds between published snapshots.
const PUBLISH_S: f64 = 0.5;
/// f32 -> bf16, round to nearest even.
fn to_bf(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// Lists of more rows (prompt chunks) are not predicted: their layers read every cold expert anyway.
const MAX_PREDICT_ROWS: usize = 16;
/// The first layers of a step, whose experts the token memo prefetches.
const MEMO_LAYERS: [usize; 2] = [0, 1];

pub struct Offload<'g> {
    pub nl: usize,
    /// Backbone layers (the decode / chunk handoffs); a layer nt is the MTP layer.
    pub nt: usize,
    pub ne: usize,
    pub group: usize,
    /// Asymmetric (OpenVINO) records: the ZP expert kernels.
    pub asym: bool,
    /// Experts per layer not in T0 (set by prepare), and T1 slots.
    cold: Cell<usize>,
    nslots: usize,
    rec: usize,
    /// Every layer's experts, most used first (heat file; else by id): T0 takes a prefix.
    order: Vec<Vec<usize>>,
    heat: bool,
    gpu: &'g Gpu,
    t0_done: Cell<bool>,
    budget: Cell<u64>,
    monitor: std::sync::Arc<std::sync::Mutex<Snapshot>>,
    published: Cell<std::time::Instant>,
    h: usize,
    /// Experts predicted per row for the next layer and for the one after it (0: none).
    pf_k: usize,
    pf2_k: usize,
    /// Multi-row lists: at most this many rows' worth of candidates per layer are read.
    pf_rows: usize,
    /// Skip the experts not ready (default; changes the output). Q4_EXPERT_SKIP_MISSING=0: read them (exact).
    skip_missing: bool,
    /// Token memo: (token, layer) -> the experts it selected there last (MEMO_LAYERS and the MTP layer); the
    /// current step's tokens (one per row); the step was started by begin_step.
    memo: Option<RefCell<std::collections::HashMap<(u32, u16), Vec<u8>>>>,
    step_tokens: RefCell<Vec<u32>>,
    stepped: Cell<bool>,
    predictor: predict::Predictor,
    pub ready: Vec<ze::Event<'g>>,
    pub done: Vec<ze::Event<'g>>,
    // after the events: fields drop in order
    _evp: ze::EventPool<'g>,
    cache: RefCell<cache::Cache<'g>>,
    heat_path: PathBuf,
}

impl<'g> Offload<'g> {
    /// T1, the tables and the handoff events; T0 comes with [`Offload::prepare`], once the engine's other buffers
    /// exist. Settings: Q4_EXPERT_CACHE_GB (T1, 2.5: holds the experts neighbouring tokens reuse; 1.5 decodes ~2 ms slower), Q4_EXPERT_PREFETCH (experts predicted per row for the next layer, 12; 0 = off),
    /// Q4_EXPERT_PREFETCH2 (for the layer after it, 4), Q4_EXPERT_PREFETCH_ROWS (multi-row lists: rows' worth of
    /// candidates per layer, 2), Q4_EXPERT_IO_THREADS (4). `routers`: every layer's router rows (bf16 [ne][h], host-readable).
    pub fn new(gpu: &'g Gpu, src: &OffloadSrc, routers: Vec<usize>, h: usize) -> Result<Offload<'g>> {
        let envf = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let envu = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (nl, ne) = (src.nl, src.ne);
        anyhow::ensure!(routers.len() == nl, "offload: {} router pointers for {nl} layers", routers.len());
        let nslots = ((envf("Q4_EXPERT_CACHE_GB", 2.5) * 1e9) as usize / src.rec).max(64);
        let pf_k = envu("Q4_EXPERT_PREFETCH", 12).min(ne);
        let pf2_k = envu("Q4_EXPERT_PREFETCH2", 4).min(ne);
        let pf_rows = envu("Q4_EXPERT_PREFETCH_ROWS", 2).max(1);
        let threads = envu("Q4_EXPERT_IO_THREADS", 4);
        // T0 order: each layer's most used experts first (heat file), else the lowest ids
        let heat_path = store::heat_path(&src.path);
        let heat = store::read_heat(&heat_path, nl, ne)?;
        let order: Vec<Vec<usize>> = (0..nl)
            .map(|l| {
                let mut order: Vec<usize> = (0..ne).collect();
                if let Some(h) = &heat {
                    order.sort_by_key(|&e| (std::cmp::Reverse(h[l * ne + e]), e));
                }
                order
            })
            .collect();
        let verify = std::env::var("Q4_EXPERT_VERIFY").map_or(true, |v| v != "0");
        let io = io::Io::new(&src.path, threads, verify.then(|| (src.sums.clone(), src.rec)))?;
        let cache = cache::Cache::new(gpu, nl, ne, src.rec, nslots, io)?;
        eprintln!("offload: T1 {nslots} slots ({:.2} GB), prefetch top {pf_k} + {pf2_k} two layers ahead, {threads} I/O threads; T0 by {} after the other buffers", cache.t1_bytes() as f64 / 1e9, if heat.is_some() { "heat" } else { "id" });
        let evp = gpu.event_pool((2 * nl) as u32, false)?;
        let ready = (0..nl).map(|i| evp.event(i as u32)).collect::<ze::Result<Vec<_>>>()?;
        let done = (0..nl).map(|i| evp.event((nl + i) as u32)).collect::<ze::Result<Vec<_>>>()?;
        Ok(Offload {
            nl,
            nt: src.nt,
            ne,
            group: src.group,
            asym: src.asym,
            cold: Cell::new(ne),
            nslots,
            rec: src.rec,
            order,
            heat: heat.is_some(),
            gpu,
            t0_done: Cell::new(false),
            budget: Cell::new(0),
            monitor: Default::default(),
            published: Cell::new(std::time::Instant::now()),
            h,
            pf_k,
            pf2_k,
            pf_rows,
            skip_missing: std::env::var("Q4_EXPERT_SKIP_MISSING").map_or(true, |v| v != "0"),
            memo: std::env::var("Q4_EXPERT_TOKEN_MEMO").map_or(true, |v| v != "0").then(Default::default),
            step_tokens: RefCell::new(vec![]),
            stepped: Cell::new(false),
            predictor: predict::Predictor::new(routers, ne, h),
            ready,
            done,
            _evp: evp,
            cache: RefCell::new(cache),
            heat_path,
        })
    }

    pub fn prepared(&self) -> bool {
        self.t0_done.get()
    }

    /// Loads T0 (once): Q4_EXPERT_GPU_RATIO of every layer's experts, else as many as the GPU memory budget leaves:
    /// min(the device's memory, the OS budget: budget::query) - the allocations so far - `reserve` (buffers the
    /// engine allocates later: prompt state, prefix checkpoints) - Q4_GPU_MARGIN_GB (0.1; raise it when other programs use the GPU). On a Windows 11 Arc B390 laptop (16.5 GiB GPU-visible) every
    /// allocation counts against the device's 17.68 GB (its DXGI budget is 18.5 GB): a run peaking at 17.66 GB
    /// worked, one over 17.68 GB failed at a launch (0x70000003).
    /// `mtp`: the MTP layer runs (its experts get a T0 share too).
    pub fn prepare(&self, reserve: u64, mtp: bool) -> Result<()> {
        if self.prepared() {
            return Ok(());
        }
        let ne = self.ne;
        let nl = if mtp { self.nl } else { self.nt };
        let os = budget::query();
        let budget = os.map_or(self.gpu.info.global_mem, |b| b.0.min(self.gpu.info.global_mem));
        let margin = (std::env::var("Q4_GPU_MARGIN_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(0.1) * 1e9) as u64;
        let used = self.gpu.allocated();
        if used + reserve + margin > budget {
            // it would fail later, at some launch: say so now (the KV cache grows with --max-ctx and --slots)
            bail!(
                "GPU memory: {:.2} GB allocated + {:.2} GB reserved + {:.2} GB margin exceed the budget of {:.2} GB even without T0; lower --max-ctx or --slots, or Q4_EXPERT_CACHE_GB",
                used as f64 / 1e9, reserve as f64 / 1e9, margin as f64 / 1e9, budget as f64 / 1e9
            );
        }
        let mut free = budget.saturating_sub(used + reserve + margin);
        // T0 is physical memory too (the iGPU's memory is the system's): what is free now, less 2 GB for the rest
        // (matters with the KV cache in CPU memory, whose stores are already committed)
        if let Some(a) = crate::kvcpu::avail_phys() {
            free = free.min(a.saturating_sub(2 << 30));
        }
        // Q4_EXPERT_T0_FULL (2): the first layers whose experts are all resident (no earlier layer predicts them;
        // they had the most reads at the handoff); with MTP also the MTP layer (Q4_EXPERT_T0_FULL_MTP, default on:
        // no earlier layer predicts it either, and every draft runs it). The MTP layer goes first, then the first
        // layers, while the other layers would get under 32 experts each.
        let recs = (free / self.rec as u64) as usize;
        let fit_with = |n_full: usize| recs.saturating_sub(n_full * ne) / (nl - n_full).max(1);
        let mut full = std::env::var("Q4_EXPERT_T0_FULL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).min(nl.saturating_sub(1));
        let mut mtp_full = mtp && self.nl > self.nt && std::env::var("Q4_EXPERT_T0_FULL_MTP").map_or(true, |v| v != "0");
        while (full > 0 || mtp_full) && fit_with(full + mtp_full as usize) < 32 {
            if mtp_full { mtp_full = false } else { full -= 1 }
        }
        let fit = fit_with(full + mtp_full as usize);
        let n0 = match std::env::var("Q4_EXPERT_GPU_RATIO").ok().and_then(|v| v.parse::<f64>().ok()) {
            Some(r) => (ne as f64 * r).floor() as usize,
            None => fit,
        }
        .min(ne);
        let s = std::time::Instant::now();
        let whole = |l: usize| l < full || (mtp_full && l == self.nt);
        let ids: Vec<Vec<usize>> = self.order.iter().enumerate().map(|(l, o)| o[..if whole(l) { ne } else if l < nl { n0 } else { 0 }].to_vec()).collect();
        self.cache.borrow_mut().load_t0(self.gpu, &ids)?;
        self.cold.set(ne - n0);
        self.t0_done.set(true);
        self.budget.set(budget);
        self.publish();
        eprintln!(
            "offload: T0 {n0}/{ne} experts per layer by {} ({:.2} GB, read in {:.1} s); GPU memory budget {:.2} GB, {:.2} GB allocated before, {:.2} GB reserved{}",
            if self.heat { "heat" } else { "id" },
            self.cache.borrow().t0_bytes() as f64 / 1e9,
            s.elapsed().as_secs_f64(),
            budget as f64 / 1e9,
            used as f64 / 1e9,
            (reserve + margin) as f64 / 1e9,
            if n0 > fit { " (Q4_EXPERT_GPU_RATIO over the budget: may fail with out of device memory)" } else { "" }
        );
        if full > 0 || mtp_full {
            eprintln!("offload: T0 holds every expert of the first {full} layer(s){}", if mtp_full { " and of the MTP layer" } else { "" });
        }
        Ok(())
    }

    /// Layers per group of the layer-grouped prefill: every chunk runs through a group before the next
    /// group starts, so T1 holds the group's cold experts across the chunks (read once per prompt, not per chunk);
    /// one layer of slots is left for the next layer's prefetch. Q4_PF_GROUP overrides.
    pub fn prefill_group(&self) -> usize {
        let auto = (self.nslots / self.cold.get().max(1)).saturating_sub(1).max(1);
        std::env::var("Q4_PF_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(auto).clamp(1, self.nt)
    }

    /// Starts reading every cold expert of layer `l1` (a chunk uses nearly all of them) into slots layer `l` may
    /// take, while the GPU runs layer l.
    pub fn prefetch_layer(&self, l1: usize, l: usize) {
        if l1 < self.nl {
            let all: Vec<usize> = (0..self.ne).collect();
            let mut c = self.cache.borrow_mut();
            c.scan = true;
            c.prefetch(l1, &all, l);
            c.scan = false;
        }
    }

    /// The layer's table (ulong[256]) for the `_t` kernels.
    pub fn table(&self, l: usize) -> *const std::ffi::c_void {
        self.cache.borrow().table(l)
    }

    /// Makes layer `l`'s experts `ids` resident and their table entries current, waiting for their reads. Layer 0
    /// starts a new step (a token or a chunk).
    pub fn ensure_all(&self, l: usize, ids: impl IntoIterator<Item = u32>) -> Result<()> {
        self.ensure_rows(l, ids, 1)
    }

    /// [`Offload::ensure_all`] for the ids of `rows` rows (a prompt chunk's is a scan of the cache).
    pub fn ensure_rows(&self, l: usize, ids: impl IntoIterator<Item = u32>, rows: usize) -> Result<()> {
        self.ensure_skip(l, ids, rows, false).map(|_| ())
    }

    /// [`Offload::ensure_rows`]; `skip`: the experts not ready are dropped instead of read (their set returned).
    fn ensure_skip(&self, l: usize, ids: impl IntoIterator<Item = u32>, rows: usize, skip: bool) -> Result<[bool; 256]> {
        let missing: [bool; 256];
        let mut wait = vec![];
        {
            let mut c = self.cache.borrow_mut();
            // (begin_step may have started this step already)
            if l == 0 && !self.stepped.replace(false) {
                c.next_step();
            }
            c.scan = rows > MAX_PREDICT_ROWS;
            let r = c.resolve(l, ids, &mut wait, skip);
            c.scan = false;
            missing = r?;
        }
        if !wait.is_empty() {
            let t = std::time::Instant::now();
            for r in &wait {
                r.wait(READ_TIMEOUT).map_err(|e| anyhow::anyhow!("offload: layer {l}: {e}"))?;
            }
            self.cache.borrow_mut().stats.stall_s += t.elapsed().as_secs_f64();
        }
        // the table entries before the GPU's release
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.published.get().elapsed().as_secs_f64() >= PUBLISH_S {
            self.publish();
        }
        Ok(missing)
    }

    /// Skipping (the default, Q4_EXPERT_SKIP_MISSING=0: off; changes the output): the rows' experts that are not ready are
    /// dropped (zero record) and each row's other routing weights (bf16 at `wts + t * wstride`, `k` per row, summing
    /// to 1) scaled by 1 / (1 - the dropped ones'); lists of more rows (prompt chunks) stay exact.
    fn ensure_sel(&self, l: usize, sel: &[u32], rows: usize, k: usize, wts: *mut u8, wstride: usize) -> Result<()> {
        let missing = self.ensure_skip(l, sel.iter().copied(), rows, rows <= MAX_PREDICT_ROWS)?;
        if missing.iter().any(|&b| b) {
            for t in 0..rows {
                let w = unsafe { std::slice::from_raw_parts_mut(wts.add(t * wstride) as *mut u16, k) };
                let ids = &sel[t * k..(t + 1) * k];
                let all: f32 = w.iter().map(|&v| predict::bf(v)).sum();
                let gone: f32 = ids.iter().zip(w.iter()).filter(|(e, _)| missing[(**e as usize).min(255)]).map(|(_, &v)| predict::bf(v)).sum();
                if gone == 0.0 {
                    continue;
                }
                let scale = if all - gone > 0.0 { all / (all - gone) } else { 0.0 };
                for (e, v) in ids.iter().zip(w.iter_mut()) {
                    *v = if missing[(*e as usize).min(255)] { 0 } else { to_bf(predict::bf(*v) * scale) };
                }
            }
            // the weights before the GPU's release
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    }

    /// The handle a monitor reads [`Snapshot`]s from.
    pub fn monitor(&self) -> std::sync::Arc<std::sync::Mutex<Snapshot>> {
        self.monitor.clone()
    }

    /// Publishes the current counters and residency.
    pub fn publish(&self) {
        let c = self.cache.borrow();
        let s = Snapshot {
            layers: self.nl,
            experts: self.ne,
            stats: c.stats,
            layer_stats: c.layer_stats.clone(),
            counts: c.counts.clone(),
            tiers: c.tiers(),
            t0_per_layer: self.ne - self.cold.get(),
            t0_bytes: c.t0_bytes() as u64,
            t1_slots: self.nslots,
            t1_used: c.t1_used(),
            t1_bytes: c.t1_bytes() as u64,
            budget: self.budget.get(),
            allocated: self.gpu.allocated(),
            heat_ranked: self.heat,
        };
        drop(c);
        *self.monitor.lock().unwrap() = s;
        self.published.set(std::time::Instant::now());
    }

    /// Serves the replayed decode step: per layer, wait for the router, then [`Offload::serve_layer`].
    pub fn serve_decode(&self, ids: &Buf<'_>, mixed: &Buf<'_>, k: usize) -> Result<()> {
        self.serve_layers(0..self.nt, ids, mixed, k)
    }

    /// The decode handoffs of `layers` (the MTP step: the MTP layer alone).
    pub fn serve_layers(&self, layers: std::ops::Range<usize>, ids: &Buf<'_>, mixed: &Buf<'_>, k: usize) -> Result<()> {
        for l in layers {
            self.wait_ready(l)?;
            self.serve_layer(l, ids, mixed, k, std::ptr::null_mut(), &self.done[l])?;
        }
        Ok(())
    }

    fn wait_ready(&self, l: usize) -> Result<()> {
        let t = std::time::Instant::now();
        while !self.ready[l].is_signalled() {
            if t.elapsed() >= READ_TIMEOUT {
                bail!("offload: layer {l} router never signalled (GPU hang or device lost)");
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// The handoffs of a replayed verify / batch list of `m` rows (row t's `k` ids at `ids + t * stride`), every
    /// backbone layer in order.
    pub fn serve_rows(&self, ids: *const u8, stride: usize, m: usize, k: usize, x: *const u8, ldx: usize) -> Result<()> {
        for l in 0..self.nt {
            self.wait_ready(l)?;
            self.serve_rows_layer(l, ids, stride, m, k, x, ldx, std::ptr::null_mut(), 0, &self.done[l])?;
        }
        Ok(())
    }

    /// One verify / batch handoff after layer `l`'s routing: every row's experts resident, then `done`; then, for a
    /// list of a few rows (verify, batch), the next layers' experts predicted from every row's MoE input (bf16 [h]
    /// at `x + t * ldx`) are prefetched.
    #[allow(clippy::too_many_arguments)]
    pub fn serve_rows_layer(&self, l: usize, ids: *const u8, stride: usize, m: usize, k: usize, x: *const u8, ldx: usize, wts: *mut u8, wstride: usize, done: &ze::Event<'_>) -> Result<()> {
        let sel: Vec<u32> = (0..m).flat_map(|t| (0..k).map(move |j| unsafe { *(ids.add(t * stride) as *const u32).add(j) })).collect();
        // copied before the release: the GPU overwrites them in the next layer
        let xs: Vec<Vec<f32>> = if self.predicts(l) && m <= MAX_PREDICT_ROWS && !x.is_null() {
            (0..m).map(|t| self.row_f32(unsafe { x.add(t * ldx) })).collect()
        } else {
            vec![]
        };
        let r = if self.skip_missing && !wts.is_null() { self.ensure_sel(l, &sel, m, k, wts, wstride) } else { self.ensure_rows(l, sel.iter().copied(), m) };
        done.host_signal()?;
        r?;
        self.remember(l, &sel, k);
        self.prefetch_ahead(l, &xs);
        Ok(())
    }

    /// Starts a step of `tokens` (one per row) whose handoffs cover `layers`: the experts the memo has for them in
    /// those layers (MEMO_LAYERS, or the MTP layer for an MTP step) are prefetched now. A step from layer 0 starts
    /// the cache's step here, so the prefetched slots count as this step's.
    pub fn begin_step(&self, tokens: &[u32], layers: &[usize]) {
        let Some(memo) = self.memo.as_ref() else { return };
        *self.step_tokens.borrow_mut() = tokens.to_vec();
        let mut c = self.cache.borrow_mut();
        let from0 = layers.contains(&0);
        if from0 {
            c.next_step();
            self.stepped.set(true);
        }
        let memo = memo.borrow();
        for &l1 in layers.iter().filter(|&&l1| l1 < self.nl) {
            let mut seen = [false; 256];
            let mut cand = vec![];
            for e in tokens.iter().filter_map(|&t| memo.get(&(t, l1 as u16))).flatten() {
                if !std::mem::replace(&mut seen[*e as usize], true) {
                    cand.push(*e as usize);
                }
            }
            c.prefetch(l1, &cand, if from0 { 0 } else { l1 });
        }
    }

    /// The memo learns the experts the step's rows selected in layer `l` (`sel`: `k` per row), for MEMO_LAYERS and
    /// the MTP layer, when the rows are the step's tokens.
    fn remember(&self, l: usize, sel: &[u32], k: usize) {
        let Some(memo) = self.memo.as_ref() else { return };
        if !(MEMO_LAYERS.contains(&l) || l == self.nt) || k == 0 {
            return;
        }
        let toks = self.step_tokens.borrow();
        if toks.len() * k != sel.len() {
            return;
        }
        let mut memo = memo.borrow_mut();
        for (t, ids) in toks.iter().zip(sel.chunks_exact(k)) {
            memo.insert((*t, l as u16), ids.iter().map(|&e| e.min(255) as u8).collect());
        }
    }

    /// Layer `l`'s handoff predicts and prefetches (some prefetch is on and a later layer exists).
    fn predicts(&self, l: usize) -> bool {
        self.pf_k + self.pf2_k > 0 && l + 1 < self.nl
    }

    /// A bf16 [h] row as f32.
    fn row_f32(&self, p: *const u8) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(p as *const u16, self.h) }.iter().map(|&v| predict::bf(v)).collect()
    }

    /// Starts reading the experts layer l + 1 (Q4_EXPERT_PREFETCH per row) and layer l + 2 (Q4_EXPERT_PREFETCH2 per
    /// row, backbone layers only) will likely select, predicted from layer l's MoE input rows `xs`; the rows' lists
    /// are merged by rank (every row's best first), at most Q4_EXPERT_PREFETCH_ROWS rows' worth per layer.
    fn prefetch_ahead(&self, l: usize, xs: &[Vec<f32>]) {
        if xs.is_empty() {
            return;
        }
        for (l1, p, lim) in [(l + 1, self.pf_k, self.nl), (l + 2, self.pf2_k, self.nt)] {
            if p == 0 || l1 >= lim || !self.predictor.has(l1) {
                continue;
            }
            let tops = self.predictor.top_rows(l1, xs, p);
            let mut seen = [false; 256];
            let mut cand = vec![];
            for r in 0..p {
                for e in tops.iter().filter_map(|t| t.get(r).copied()) {
                    if e < 256 && !std::mem::replace(&mut seen[e], true) {
                        cand.push(e);
                    }
                }
            }
            cand.truncate(p * xs.len().min(self.pf_rows));
            self.cache.borrow_mut().prefetch(l1, &cand, l);
        }
    }

    /// One decode handoff after layer `l`'s router (its ids are in `ids`): make the `k` experts resident, signal
    /// `done`, then prefetch layer l + 1's predicted experts from this layer's MoE input `mixed` (bf16 [h]). Also
    /// called by the CPU split's host loop (the handoff is one of its points then).
    pub fn serve_layer(&self, l: usize, ids: &Buf<'_>, mixed: &Buf<'_>, k: usize, wts: *mut u8, done: &ze::Event<'_>) -> Result<()> {
        let k = k.min(16);
        let sel: [u32; 16] = std::array::from_fn(|i| if i < k { unsafe { *(ids.ptr as *const u32).add(i) } } else { 0 });
        // copied before the release: the GPU overwrites it in the next layer
        let xs = if self.predicts(l) { vec![self.row_f32(mixed.ptr as *const u8)] } else { vec![] };
        let r = if self.skip_missing && !wts.is_null() { self.ensure_sel(l, &sel[..k], 1, k, wts, 0) } else { self.ensure_all(l, sel[..k].iter().copied()) };
        // release the GPU even on an error (the step then fails after the fence)
        done.host_signal()?;
        r?;
        self.remember(l, &sel[..k], k);
        self.prefetch_ahead(l, &xs);
        Ok(())
    }

    /// Resets the handoff events after the step's fence.
    pub fn reset_events(&self) -> Result<()> {
        self.step_tokens.borrow_mut().clear();
        for e in self.ready.iter().chain(self.done.iter()) {
            e.host_reset()?;
        }
        Ok(())
    }

    /// Adds this run's expert use counts to the heat file `path` (default: the one T0 was ranked by).
    pub fn save_heat(&self, path: Option<&std::path::Path>) -> Result<()> {
        let c = self.cache.borrow();
        store::add_heat(path.unwrap_or(&self.heat_path), c.nl, c.ne, &c.counts)
    }

    pub fn stats(&self) -> Stats {
        self.cache.borrow().stats
    }

    /// Per layer: uses served from T0, T1, a prefetched slot, a read at the handoff.
    pub fn layer_stats(&self) -> Vec<[u64; 4]> {
        self.cache.borrow().layer_stats.clone()
    }
}
