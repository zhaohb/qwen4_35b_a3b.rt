//! KV cache in process memory (Q4_KV_CPU=1): the attention layers' K / V (KV8 cells) live in a
//! host store per (layer, sequence slot) instead of GPU-visible memory; the GPU keeps the indexer keys and one staging
//! area. Per attention layer, after the indexer's selection:
//! - the step's new rows were written by attn_kv_prep(_m) into staging rows 0 .. m (through `kvctl`: row t's pos = t);
//! - the host writes them back to the store, gathers the other selected positions' rows into staging rows m .., and
//!   writes the selection remapped to staging rows into `sel2`;
//! - the attention kernels read the staging area through `sel2`: the same bytes in the same order as the GPU cache,
//!   so the output equals KV8-on-GPU bit for bit.
//!
//! Replayed lists hand off (barrier + signal `ready[l]`, wait `done[l]`); eager walks serve at a host sync.
//!
//! Decode and verify rows (one slot) use a persistent staging area per layer instead: rows 0 .. PERS_NEW for the new
//! rows, the rest a cache of positions (most of a step's selection is the previous step's), so a step copies only the
//! positions it did not hold. A position's cached copy is dropped whenever that position is written (any path: a
//! rewound verify, a new prompt, another slot's run), so the cache never serves stale rows.
//! Q4_KV_CPU_CHECK=1 keeps the GPU cache too (written alongside) and compares every staged row with it.

use anyhow::{Context, Result, bail};
use std::cell::RefCell;
use ze::{Buf, Gpu, MemKind};

/// Selected positions per row the decode / chunk `sel` buffers hold (engine MAX_SEL).
pub const MAX_SEL: usize = 4096;

/// Rows at the start of a persistent staging area for the step's new rows (verify rows at most).
pub const PERS_NEW: usize = 8;
const NONE: u32 = u32::MAX;

/// The persistent staging area of one attention layer (decode / verify of slot `seq`).
struct Pers<'g> {
    k: Buf<'g>,
    v: Buf<'g>,
    seq: usize,
    /// Slot -> position held (NONE), position -> slot (NONE; max_ctx entries: no hashing on the hot path).
    owner: Vec<u32>,
    slot_of: Vec<u32>,
    /// Slot -> the step that last selected it (not to be evicted within that step).
    used: Vec<u32>,
    step: u32,
    clock: usize,
}

impl Pers<'_> {
    fn clear(&mut self) {
        for &q in self.owner.iter().filter(|&&q| q != NONE) {
            self.slot_of[q as usize] = NONE;
        }
        self.owner.fill(NONE);
    }
    fn drop_pos(&mut self, p: usize) {
        let c = std::mem::replace(&mut self.slot_of[p], NONE);
        if c != NONE {
            self.owner[c as usize] = NONE;
        }
    }
}

/// Where a handoff's rows are: the decode buffers (one row) or the chunk / verify / batch buffers (m rows).
#[derive(Clone, Copy)]
pub struct Site {
    /// Rows.
    pub m: usize,
    /// The rows' control blocks (u32 [pos, token, pos | slot, nsel] each `ctl_stride` bytes) and selections (u32,
    /// each `sel_stride` bytes).
    pub ctl: *const u8,
    pub ctl_stride: usize,
    pub sel: *const u8,
    pub sel_stride: usize,
}

pub struct KvCpu<'g> {
    /// Bytes of one position's K (nkv KV8 rows; V the same).
    cell: usize,
    max_ctx: usize,
    nseq: usize,
    /// Per layer (None: no attention there or not created yet): K and V, nseq * max_ctx cells each.
    stores: RefCell<Vec<Option<(Vec<u8>, Vec<u8>)>>>,
    pub stage_k: Buf<'g>,
    pub stage_v: Buf<'g>,
    /// Staging rows.
    cap: usize,
    /// Control blocks with pos = t (attn_kv_prep(_m) write new row t to staging row t) and the remapped selections
    /// (rows of MAX_SEL u32, the chunk sel stride), `rows` of each.
    pub kvctl: Buf<'g>,
    pub sel2: Buf<'g>,
    rows: usize,
    /// Position -> staging row during one handoff (generation-stamped: no clearing).
    map: RefCell<(u32, Vec<u32>, Vec<u32>)>,
    pub ready: Vec<ze::Event<'g>>,
    pub done: Vec<ze::Event<'g>>,
    _evp: ze::EventPool<'g>,
    /// Q4_KV_CPU_CHECK: the GPU cache kept (host-readable) to compare with.
    pub check: bool,
    /// Per layer: the persistent staging area (decode / verify), sized for `pers_rows` verify rows.
    pers: RefCell<Vec<Option<Pers<'g>>>>,
    pers_rows: std::cell::Cell<usize>,
    /// Selected positions per row at most (indexer budget + ratio).
    per_row: usize,
    /// Rows copied in / written back, handoffs (for the monitor / logs).
    pub stats: std::cell::Cell<(u64, u64, u64)>,
}

impl<'g> KvCpu<'g> {
    /// `layers`: events for layer indices 0 .. layers (the backbone and the MTP layer); stores are added per attention
    /// layer with [`KvCpu::add_layer`].
    pub fn new(gpu: &'g Gpu, layers: usize, nkv: usize, row_bytes: usize, max_ctx: usize, nseq: usize, per_row: usize) -> Result<KvCpu<'g>> {
        let cell = nkv * row_bytes;
        let cap = std::env::var("Q4_KV_CPU_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(65536usize).max(MAX_SEL + 16);
        let stage_k = gpu.alloc(MemKind::Shared, cap * cell, 4096).context("KV staging")?;
        let stage_v = gpu.alloc(MemKind::Shared, cap * cell, 4096).context("KV staging")?;
        let evp = gpu.event_pool((2 * layers) as u32, false)?;
        let ready = (0..layers).map(|i| evp.event(i as u32)).collect::<ze::Result<Vec<_>>>()?;
        let done = (0..layers).map(|i| evp.event((layers + i) as u32)).collect::<ze::Result<Vec<_>>>()?;
        let mut k = KvCpu {
            cell,
            max_ctx,
            nseq,
            stores: RefCell::new(vec![]),
            stage_k,
            stage_v,
            cap,
            kvctl: gpu.alloc(MemKind::Shared, 64, 256)?,
            sel2: gpu.alloc(MemKind::Shared, MAX_SEL * 4, 256)?,
            rows: 0,
            map: RefCell::new((0, vec![0; nseq * max_ctx], vec![0; nseq * max_ctx])),
            ready,
            done,
            _evp: evp,
            check: std::env::var("Q4_KV_CPU_CHECK").is_ok_and(|v| v == "1"),
            stats: Default::default(),
            pers: RefCell::new(vec![]),
            pers_rows: std::cell::Cell::new(1),
            per_row,
        };
        k.ensure_rows(gpu, 1)?;
        Ok(k)
    }

    /// Room for `rows` rows per handoff (chunk / verify / batch rows).
    pub fn ensure_rows(&mut self, gpu: &'g Gpu, rows: usize) -> Result<()> {
        if rows <= self.rows {
            return Ok(());
        }
        let mut c = gpu.alloc(MemKind::Shared, rows * 16, 256)?;
        for (t, v) in c.as_slice_mut::<u32>().chunks_mut(4).enumerate() {
            v.copy_from_slice(&[t as u32, 0, t as u32, 0]);
        }
        self.kvctl = c;
        self.sel2 = gpu.alloc(MemKind::Shared, rows * MAX_SEL * 4, 256)?;
        self.rows = rows;
        Ok(())
    }

    /// The host store of attention layer `l` (zeroed; pages committed on first touch).
    pub fn add_layer(&self, l: usize) -> Result<()> {
        let n = self.nseq * self.max_ctx * self.cell;
        let mut st = self.stores.borrow_mut();
        if st.len() <= l {
            st.resize_with(l + 1, || None);
        }
        if st[l].is_none() {
            let mut k = Vec::new();
            let mut v = Vec::new();
            k.try_reserve_exact(n).and_then(|_| v.try_reserve_exact(n)).with_context(|| format!("KV store of layer {l}: {:.2} GB", 2.0 * n as f64 / 1e9))?;
            k.resize(n, 0);
            v.resize(n, 0);
            st[l] = Some((k, v));
        }
        Ok(())
    }

    /// Persistent staging areas of every layer with a store, for verify lists of up to `rows` rows (the union of their
    /// selections must fit). Call before lists are recorded (they keep the buffers' addresses).
    pub fn ensure_pers(&self, gpu: &'g Gpu, rows: usize) -> Result<()> {
        let rows = rows.max(self.pers_rows.get()).min(PERS_NEW);
        self.pers_rows.set(rows);
        let n = PERS_NEW + rows * self.per_row;
        let st = self.stores.borrow();
        let mut pv = self.pers.borrow_mut();
        pv.resize_with(st.len(), || None);
        for (l, s) in st.iter().enumerate() {
            if s.is_some() && pv[l].as_ref().is_none_or(|p| p.owner.len() < n) {
                pv[l] = Some(Pers {
                    k: gpu.alloc(MemKind::Shared, n * self.cell, 4096).context("KV persistent staging")?,
                    v: gpu.alloc(MemKind::Shared, n * self.cell, 4096).context("KV persistent staging")?,
                    seq: usize::MAX,
                    owner: vec![NONE; n],
                    slot_of: vec![NONE; self.max_ctx],
                    used: vec![0; n],
                    step: 0,
                    clock: PERS_NEW,
                });
            }
        }
        Ok(())
    }

    /// Layer `l`'s persistent staging area (K, V) for the kernels.
    pub fn pers_ptrs(&self, l: usize) -> Result<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        let pv = self.pers.borrow();
        let p = pv.get(l).and_then(|p| p.as_ref()).with_context(|| format!("KV persistent staging of layer {l} missing"))?;
        Ok((p.k.ptr, p.v.ptr))
    }

    pub fn pers_bytes(&self) -> usize {
        self.pers.borrow().iter().flatten().map(|p| p.k.size + p.v.size).sum()
    }

    /// Decode / verify handoff of layer `l` (rows of slot `seq`) through its persistent staging area: the new rows
    /// (staging rows 0 .. m) back to the store, every other selected position from the cache or copied in.
    pub fn serve_pers(&self, l: usize, site: Site, seq: usize, gpu_kv: Option<(*const u8, *const u8, usize)>) -> Result<()> {
        let cell = self.cell;
        let mut st = self.stores.borrow_mut();
        let (sk, sv) = st.get_mut(l).and_then(|s| s.as_mut()).with_context(|| format!("KV store of layer {l} missing"))?;
        let mut pv = self.pers.borrow_mut();
        let p = pv.get_mut(l).and_then(|p| p.as_mut()).with_context(|| format!("KV persistent staging of layer {l} missing"))?;
        let ctl = |t: usize, i: usize| unsafe { *(site.ctl.add(t * site.ctl_stride) as *const u32).add(i) } as usize;
        anyhow::ensure!(site.m <= PERS_NEW && site.m <= self.pers_rows.get(), "KV handoff of {} rows through the persistent staging (room for {})", site.m, self.pers_rows.get());
        anyhow::ensure!(seq < self.nseq, "KV handoff of slot {seq}");
        let (pk, pvb) = (p.k.ptr as *mut u8, p.v.ptr as *mut u8);
        if p.seq != seq {
            p.clear();
            p.seq = seq;
        }
        // the new rows back to the store (their positions' older cached copies dropped)
        let mut newpos = [usize::MAX; PERS_NEW];
        for t in 0..site.m {
            let q = ctl(t, 0);
            if q >= self.max_ctx {
                bail!("KV write of slot {seq} position {q} (context {})", self.max_ctx);
            }
            let at = (seq * self.max_ctx + q) * cell;
            unsafe {
                std::ptr::copy_nonoverlapping(pk.add(t * cell), sk.as_mut_ptr().add(at), cell);
                std::ptr::copy_nonoverlapping(pvb.add(t * cell), sv.as_mut_ptr().add(at), cell);
            }
            p.drop_pos(q);
            newpos[t] = q;
        }
        p.step = p.step.wrapping_add(1);
        if p.step == 0 {
            p.used.fill(0);
            p.step = 1;
        }
        let step = p.step;
        let n_slots = p.owner.len();
        let mut copied = 0u64;
        for t in 0..site.m {
            let n = ctl(t, 3);
            if n > MAX_SEL {
                bail!("KV handoff: row {t} selects {n} positions (at most {MAX_SEL})");
            }
            let sel = unsafe { std::slice::from_raw_parts(site.sel.add(t * site.sel_stride) as *const u32, n) };
            let out = unsafe { std::slice::from_raw_parts_mut((self.sel2.ptr as *mut u8).add(t * site.sel_stride) as *mut u32, n) };
            for (o, &q) in out.iter_mut().zip(sel) {
                let q = q as usize;
                if q >= self.max_ctx {
                    bail!("KV handoff: row {t} selects position {q} (context {})", self.max_ctx);
                }
                if let Some(j) = newpos[..site.m].iter().position(|&x| x == q) {
                    *o = j as u32;
                    continue;
                }
                let c = match p.slot_of[q] {
                    c if c != NONE => c as usize,
                    _ => {
                        // a slot this step has not selected (least recently filled first: a clock)
                        let mut found = None;
                        for _ in PERS_NEW..n_slots {
                            let c = p.clock;
                            p.clock = if c + 1 >= n_slots { PERS_NEW } else { c + 1 };
                            if p.used[c] != step {
                                found = Some(c);
                                break;
                            }
                        }
                        let c = found.with_context(|| format!("KV persistent staging of layer {l} full ({n_slots} rows)"))?;
                        if p.owner[c] != NONE {
                            p.slot_of[p.owner[c] as usize] = NONE;
                        }
                        let key = seq * self.max_ctx + q;
                        unsafe {
                            std::ptr::copy_nonoverlapping(sk.as_ptr().add(key * cell), pk.add(c * cell), cell);
                            std::ptr::copy_nonoverlapping(sv.as_ptr().add(key * cell), pvb.add(c * cell), cell);
                        }
                        p.owner[c] = q as u32;
                        p.slot_of[q] = c as u32;
                        copied += 1;
                        c
                    }
                };
                p.used[c] = step;
                *o = c as u32;
            }
        }
        if let Some((gk, gv, slot_bytes)) = gpu_kv {
            for t in 0..site.m {
                let n = ctl(t, 3);
                let sel = unsafe { std::slice::from_raw_parts(site.sel.add(t * site.sel_stride) as *const u32, n) };
                let out = unsafe { std::slice::from_raw_parts((self.sel2.ptr as *const u8).add(t * site.sel_stride) as *const u32, n) };
                for (&q, &i) in sel.iter().zip(out) {
                    for (gb, sb) in [(gk, pk), (gv, pvb)] {
                        let a = unsafe { std::slice::from_raw_parts(gb.add(seq * slot_bytes + q as usize * cell), cell) };
                        let b = unsafe { std::slice::from_raw_parts(sb.add(i as usize * cell), cell) };
                        if a != b {
                            bail!("KV check: layer {l} slot {seq} position {q} differs from the GPU cache (persistent staging)");
                        }
                    }
                }
            }
        }
        let (a, b, c) = self.stats.get();
        self.stats.set((a + copied, b + site.m as u64, c + 1));
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Bytes of the host stores.
    pub fn store_bytes(&self) -> usize {
        self.stores.borrow().iter().flatten().map(|(k, v)| k.len() + v.len()).sum()
    }

    pub fn stage_bytes(&self) -> usize {
        self.stage_k.size + self.stage_v.size
    }

    /// Fills every store with `b` (the engine's Q4_FILL reset).
    pub fn fill(&self, b: u8) {
        for (k, v) in self.stores.borrow_mut().iter_mut().flatten() {
            k.fill(b);
            v.fill(b);
        }
        for p in self.pers.borrow_mut().iter_mut().flatten() {
            p.clear();
        }
    }

    /// One handoff of layer `l` (a replayed list's: every row in one staging fill): rows of `site`, row t of sequence
    /// slot `seq_of(t)`. `gpu_kv`: the layer's GPU cache (K, V, bytes per slot) when checking.
    pub fn serve(&self, l: usize, site: Site, seq_of: &dyn Fn(usize) -> usize, gpu_kv: Option<(*const u8, *const u8, usize)>) -> Result<()> {
        let cap = self.cap;
        self.serve_groups(l, site, seq_of, gpu_kv, &mut |t0, t1| {
            anyhow::ensure!(t0 == 0 && t1 == site.m, "KV staging full: the rows' selections need more than {cap} rows (Q4_KV_CPU_STAGE)");
            Ok(())
        })
    }

    /// Layer `l`'s handoff in groups of rows: the new rows written back once (they stay at staging rows 0 .. m), then
    /// rows t0 .. t1 whose other selected positions fit the staging area gathered, their selections remapped into
    /// sel2, and `launch(t0, t1)` called (it runs those rows' attention and waits for it) before the next group.
    pub fn serve_groups(&self, l: usize, site: Site, seq_of: &dyn Fn(usize) -> usize, gpu_kv: Option<(*const u8, *const u8, usize)>,
                        launch: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<()> {
        let cell = self.cell;
        let mut st = self.stores.borrow_mut();
        let (sk, sv) = st.get_mut(l).and_then(|s| s.as_mut()).with_context(|| format!("KV store of layer {l} missing"))?;
        let (stk, stv) = (self.stage_k.ptr as *mut u8, self.stage_v.ptr as *mut u8);
        let ctl = |t: usize, i: usize| unsafe { *(site.ctl.add(t * site.ctl_stride) as *const u32).add(i) } as usize;
        anyhow::ensure!(site.m <= self.rows, "KV handoff of {} rows, room for {}", site.m, self.rows);
        // the new rows back to the store (the persistent staging's copies of those positions dropped)
        let mut pv = self.pers.borrow_mut();
        let mut pers = pv.get_mut(l).and_then(|p| p.as_mut());
        for t in 0..site.m {
            let (s, p) = (seq_of(t), ctl(t, 0));
            if s >= self.nseq || p >= self.max_ctx {
                bail!("KV write of slot {s} position {p} (context {})", self.max_ctx);
            }
            let at = (s * self.max_ctx + p) * cell;
            unsafe {
                std::ptr::copy_nonoverlapping(stk.add(t * cell), sk.as_mut_ptr().add(at), cell);
                std::ptr::copy_nonoverlapping(stv.add(t * cell), sv.as_mut_ptr().add(at), cell);
            }
            if let Some(ps) = pers.as_mut().filter(|ps| ps.seq == s) {
                ps.drop_pos(p);
            }
        }
        drop(pv);
        let mut map = self.map.borrow_mut();
        let (stamp, mg, mv) = &mut *map;
        let mut copied = 0u64;
        let mut t0 = 0;
        while t0 < site.m {
            *stamp = stamp.wrapping_add(1);
            if *stamp == 0 {
                mg.fill(0);
                *stamp = 1;
            }
            let g = *stamp;
            // the new rows are at staging row t
            for t in 0..site.m {
                let key = seq_of(t) * self.max_ctx + ctl(t, 0);
                mg[key] = g;
                mv[key] = t as u32;
            }
            // rows while their other positions fit, each gathered once at the next free staging row
            let mut next = site.m;
            let mut t = t0;
            while t < site.m {
                let s = seq_of(t);
                let n = ctl(t, 3);
                if n > MAX_SEL {
                    bail!("KV handoff: row {t} selects {n} positions (at most {MAX_SEL})");
                }
                let sel = unsafe { std::slice::from_raw_parts(site.sel.add(t * site.sel_stride) as *const u32, n) };
                if let Some(&p) = sel.iter().find(|&&p| p as usize >= self.max_ctx) {
                    bail!("KV handoff: row {t} selects position {p} (context {})", self.max_ctx);
                }
                let unseen = sel.iter().filter(|&&p| mg[s * self.max_ctx + p as usize] != g).count();
                if next + unseen > self.cap {
                    if t == t0 {
                        bail!("KV staging full: row {t} alone needs {} rows, {} available (Q4_KV_CPU_STAGE)", site.m + unseen, self.cap);
                    }
                    break;
                }
                let out = unsafe { std::slice::from_raw_parts_mut((self.sel2.ptr as *mut u8).add(t * site.sel_stride) as *mut u32, n) };
                for (o, &p) in out.iter_mut().zip(sel) {
                    let key = s * self.max_ctx + p as usize;
                    if mg[key] != g {
                        unsafe {
                            std::ptr::copy_nonoverlapping(sk.as_ptr().add(key * cell), stk.add(next * cell), cell);
                            std::ptr::copy_nonoverlapping(sv.as_ptr().add(key * cell), stv.add(next * cell), cell);
                        }
                        mg[key] = g;
                        mv[key] = next as u32;
                        next += 1;
                        copied += 1;
                    }
                    *o = mv[key];
                }
                t += 1;
            }
            if let Some((gk, gv, slot_bytes)) = gpu_kv {
                // every staged row equals the GPU cache's row of its position
                for r in t0..t {
                    let s = seq_of(r);
                    let n = ctl(r, 3);
                    let sel = unsafe { std::slice::from_raw_parts(site.sel.add(r * site.sel_stride) as *const u32, n) };
                    let out = unsafe { std::slice::from_raw_parts((self.sel2.ptr as *const u8).add(r * site.sel_stride) as *const u32, n) };
                    for (&p, &i) in sel.iter().zip(out) {
                        for (gb, sb) in [(gk, stk), (gv, stv)] {
                            let a = unsafe { std::slice::from_raw_parts(gb.add(s * slot_bytes + p as usize * cell), cell) };
                            let b = unsafe { std::slice::from_raw_parts(sb.add(i as usize * cell), cell) };
                            if a != b {
                                bail!("KV check: layer {l} slot {s} position {p} differs from the GPU cache");
                            }
                        }
                    }
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            launch(t0, t)?;
            t0 = t;
        }
        let (a, b, c) = self.stats.get();
        self.stats.set((a + copied, b + site.m as u64, c + 1));
        Ok(())
    }

    /// Resets the handoff events after a fence.
    pub fn reset_events(&self) -> Result<()> {
        for e in self.ready.iter().chain(self.done.iter()) {
            e.host_reset()?;
        }
        Ok(())
    }
}

/// Physical memory free for the stores (Windows: GlobalMemoryStatusEx ullAvailPhys); None where unknown.
pub fn avail_phys() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virt: u64,
            avail_virt: u64,
            avail_ext: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemoryStatusEx) -> i32;
        }
        let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
        m.len = std::mem::size_of::<MemoryStatusEx>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some(m.avail_phys);
        }
        None
    }
    #[cfg(not(windows))]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
}
