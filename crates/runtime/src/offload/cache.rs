//! Where each expert record is: T0 (static, host USM), T1 (slot cache, host USM, filled by unbuffered reads) or the
//! expert file, and the per-layer expert table `etab[l][256]` of record addresses the `_t` kernels read.
//!
//! Slots: a slot may be taken by layer l of the current step once its read is complete and the layer that last used
//! (or prefetched) it has run: an earlier layer of this step, or an earlier step. Least recently used first.

use super::io::{Flag, Io};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use ze::{Buf, Gpu, MemKind};

struct Slot {
    key: Option<(u16, u16)>,
    /// (step, layer) of the last use or prefetch.
    last: (u64, u16),
    /// The read that filled it.
    read: Option<Flag>,
    /// Prefetched and not used yet.
    pf: bool,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub t0: u64,
    pub t1: u64,
    /// Uses served by a prefetched slot (its first use).
    pub pf_hit: u64,
    /// Reads started at the handoff (not prefetched).
    pub miss: u64,
    pub prefetched: u64,
    /// Seconds the handoffs waited for reads.
    pub stall_s: f64,
}

pub struct Cache<'g> {
    pub nl: usize,
    pub ne: usize,
    rec: usize,
    // before the slot memory: fields drop in order (queued reads end before T1 is freed)
    io: Io,
    etab: Buf<'g>,
    /// T0 (allocated by load_t0) and its base address (0 before).
    t0: Option<Buf<'g>>,
    t0_base: u64,
    t1: Buf<'g>,
    t0_of: Vec<Vec<u32>>,
    t1_of: HashMap<(u16, u16), u32>,
    slots: Vec<Slot>,
    step: u64,
    /// Uses per (layer, expert) since the start (the heat file).
    pub counts: Vec<u64>,
    pub stats: Stats,
    /// Per layer: uses served from T0, T1, a prefetched slot, a read at the handoff.
    pub layer_stats: Vec<[u64; 4]>,
}

impl<'g> Cache<'g> {
    /// T1 with `nslots` slots and the tables; T0 comes later ([`Cache::load_t0`]), sized from what is left.
    pub fn new(gpu: &'g Gpu, nl: usize, ne: usize, rec: usize, nslots: usize, io: Io) -> Result<Cache<'g>> {
        let mut etab = gpu.alloc(MemKind::Shared, nl * 256 * 8, 4096)?;
        let t1 = gpu.alloc(MemKind::Host, nslots.max(1) * rec, 1 << 21).context("offload T1")?;
        // every entry at slot 0 until a step makes its expert resident (a step writes the entry of every expert it
        // selects before its kernels run)
        etab.as_slice_mut::<u64>().fill(t1.ptr as u64);
        Ok(Cache {
            nl,
            ne,
            rec,
            io,
            etab,
            t0: None,
            t0_base: 0,
            t1,
            t0_of: vec![vec![u32::MAX; ne]; nl],
            t1_of: HashMap::new(),
            slots: (0..nslots).map(|_| Slot { key: None, last: (0, 0), read: None, pf: false }).collect(),
            step: 1,
            counts: vec![0; nl * ne],
            layer_stats: vec![[0; 4]; nl],
            stats: Stats::default(),
        })
    }

    /// T0: `ids[l]` of every layer read from the expert file through the pool (the disk at queue depth 4+), their
    /// table entries set.
    pub fn load_t0(&mut self, gpu: &'g Gpu, ids: &[Vec<usize>]) -> Result<()> {
        anyhow::ensure!(self.t0.is_none(), "offload: T0 loaded twice");
        let (n, rec, ne) = (ids.iter().map(|v| v.len()).sum::<usize>(), self.rec, self.ne);
        if n == 0 {
            return Ok(());
        }
        let t0 = gpu.alloc(MemKind::Host, n * rec, 1 << 21).context("offload T0")?;
        let mut reads = vec![];
        let mut i = 0;
        for (l, ids) in ids.iter().enumerate() {
            for &e in ids {
                reads.push(self.io.submit(unsafe { (t0.ptr as *mut u8).add(i * rec) }, ((l * ne + e) * rec) as u64, rec, true));
                self.t0_of[l][e] = i as u32;
                i += 1;
            }
        }
        for r in reads {
            r.wait(std::time::Duration::from_secs(60)).context("offload: reading T0 from the expert file")?;
        }
        let tab = self.etab.as_slice_mut::<u64>();
        for (l, of) in self.t0_of.iter().enumerate() {
            for (e, &i) in of.iter().enumerate().filter(|v| *v.1 != u32::MAX) {
                tab[l * 256 + e] = t0.ptr as u64 + i as u64 * rec as u64;
            }
        }
        self.t0_base = t0.ptr as u64;
        self.t0 = Some(t0);
        Ok(())
    }

    /// Where every expert is now (layer-major): 0 T0, 1 T1 (read complete), 2 the expert file.
    pub fn tiers(&self) -> Vec<u8> {
        let mut t = vec![2u8; self.nl * self.ne];
        for (&(l, e), &i) in &self.t1_of {
            if !self.slots[i as usize].read.as_ref().is_some_and(Flag::pending) {
                t[l as usize * self.ne + e as usize] = 1;
            }
        }
        for (l, of) in self.t0_of.iter().enumerate() {
            for (e, &i) in of.iter().enumerate() {
                if i != u32::MAX {
                    t[l * self.ne + e] = 0;
                }
            }
        }
        t
    }

    /// T1 slots holding an expert.
    pub fn t1_used(&self) -> usize {
        self.slots.iter().filter(|s| s.key.is_some()).count()
    }

    pub fn t0_bytes(&self) -> usize {
        self.t0.as_ref().map_or(0, |b| b.size)
    }

    pub fn t1_bytes(&self) -> usize {
        self.t1.size
    }

    /// The layer's table (ulong[256]) for the `_t` kernels.
    pub fn table(&self, l: usize) -> *const std::ffi::c_void {
        unsafe { (self.etab.ptr as *const u64).add(l * 256) as *const std::ffi::c_void }
    }

    /// Starts a new step (a token or a chunk): every slot of earlier steps becomes reusable.
    pub fn next_step(&mut self) {
        self.step += 1;
    }

    /// The least recently used slot layer `l` may take.
    fn pick(&self, l: usize) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.key.is_none() {
                return Some(i);
            }
            let free = (s.last.0 < self.step || (s.last.0 == self.step && (s.last.1 as usize) < l)) && !s.read.as_ref().is_some_and(Flag::pending);
            if free && best.is_none_or(|b| s.last < self.slots[b].last) {
                best = Some(i);
            }
        }
        best
    }

    /// Starts reading expert `e` of layer `l` into a slot layer `taker` may take, marked as used by layer `l`;
    /// `urgent`: a handoff waits for it (read before queued prefetches).
    fn load(&mut self, l: usize, e: usize, taker: usize, urgent: bool) -> Option<usize> {
        let i = self.pick(taker)?;
        if let Some(k) = self.slots[i].key.take() {
            self.t1_of.remove(&k);
        }
        let dst = unsafe { (self.t1.ptr as *mut u8).add(i * self.rec) };
        let read = self.io.submit(dst, ((l * self.ne + e) * self.rec) as u64, self.rec, urgent);
        self.slots[i] = Slot { key: Some((l as u16, e as u16)), last: (self.step, l as u16), read: Some(read), pf: false };
        self.t1_of.insert((l as u16, e as u16), i as u32);
        Some(i)
    }

    /// Makes layer `l`'s experts `ids` resident and writes their table entries; the reads to wait for (in flight)
    /// are added to `wait`.
    pub fn resolve(&mut self, l: usize, ids: impl IntoIterator<Item = u32>, wait: &mut Vec<Flag>) -> Result<()> {
        let rec = self.rec as u64;
        let tab = self.etab.ptr as *mut u64;
        let mut seen = [false; 256];
        for e in ids {
            let e = e as usize;
            if e >= self.ne.min(256) {
                bail!("offload: expert id {e} out of range (layer {l})");
            }
            self.counts[l * self.ne + e] += 1;
            if std::mem::replace(&mut seen[e], true) {
                continue;
            }
            let addr = if self.t0_of[l][e] != u32::MAX {
                self.stats.t0 += 1;
                self.layer_stats[l][0] += 1;
                self.t0_base + self.t0_of[l][e] as u64 * rec
            } else {
                let i = match self.t1_of.get(&(l as u16, e as u16)) {
                    Some(&i) => {
                        let s = &mut self.slots[i as usize];
                        s.last = (self.step, l as u16);
                        if std::mem::take(&mut s.pf) {
                            self.stats.pf_hit += 1;
                            self.layer_stats[l][2] += 1;
                        } else {
                            self.stats.t1 += 1;
                            self.layer_stats[l][1] += 1;
                        }
                        i as usize
                    }
                    None => {
                        self.stats.miss += 1;
                        self.layer_stats[l][3] += 1;
                        self.load(l, e, l, true).with_context(|| format!("offload: all {} T1 slots in use (layer {l})", self.slots.len()))?
                    }
                };
                if let Some(r) = self.slots[i].read.as_ref().filter(|r| r.pending()) {
                    wait.push(r.clone());
                }
                self.t1.ptr as u64 + i as u64 * rec
            };
            unsafe { tab.add(l * 256 + e).write_volatile(addr) };
        }
        Ok(())
    }

    /// Starts reading the experts `cand` of layer `l1` that are not resident, into slots layer `l` may take (the
    /// GPU may still run layer l); stops when none is free. Resident ones are kept for layer l1.
    pub fn prefetch(&mut self, l1: usize, cand: &[usize], l: usize) {
        for &e in cand {
            if self.t0_of[l1][e] != u32::MAX {
                continue;
            }
            if let Some(&i) = self.t1_of.get(&(l1 as u16, e as u16)) {
                let s = &mut self.slots[i as usize];
                s.last = s.last.max((self.step, l1 as u16));
                continue;
            }
            let Some(i) = self.load(l1, e, l, false) else { break };
            self.slots[i].pf = true;
            self.stats.prefetched += 1;
        }
    }
}
