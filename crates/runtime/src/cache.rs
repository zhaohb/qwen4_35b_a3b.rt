//! P5 prefix cache (plan §4.3): checkpoints of the fixed-size state at prompt positions (GDN recurrent states,
//! conv windows, PLE history ring, pos and history), LRU over `Q4_CKPT_SLOTS` slots (default 4, ~70 MB each).
//! KV / indexer entries are position-indexed and are not copied: a checkpoint is usable while the engine's current
//! history starts with its history (every position below it still holds that history's KV; later runs only write
//! from their restore point up). A miss clears only the fixed-size state (not the KV) so the other checkpoints
//! survive it. Checkpoints sit on chunk boundaries of the prefill that saved them, with the MTP rows of that chunk
//! computed from the prompt's next token, so a resumed prefill runs the same rows as an uncached one.
use super::*;

pub struct Ckpt<'g> {
    pos: u32,
    history: Vec<u32>,
    /// Image spans (start, tokens, hash) inside the history (image tokens share one id: their content is keyed).
    media: Vec<(usize, usize, u64)>,
    gdn: Vec<Option<Buf<'g>>>,
    conv: Vec<Option<Buf<'g>>>,
    ple: Buf<'g>,
    /// The sequence slot whose KV holds the history (the checkpoint only restores into that slot).
    seq: usize,
    /// The indexer raw-key ring (KV cache in CPU memory): the open block's rows per attention layer (a ring slot can
    /// be rewritten by a later run past the checkpoint position).
    ikr: Vec<Vec<u8>>,
    valid: bool,
    used: u64,
}

/// Checkpoint slots and their LRU clock.
#[derive(Default)]
pub struct Cache<'g> {
    slots: Vec<Ckpt<'g>>,
    clock: u64,
}

pub(super) fn ckpt_slots() -> usize {
    std::env::var("Q4_CKPT_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

impl<'g> Engine<'g> {
    /// A free or least recently used slot (allocated on first use).
    fn ckpt_slot(&mut self) -> Result<usize> {
        let cache = &mut self.ckpt;
        if let Some(i) = cache.slots.iter().position(|c| !c.valid) {
            return Ok(i);
        }
        if cache.slots.len() < ckpt_slots().max(1) {
            let gpu = self.gpu;
            let ns = self.nseq;
            let dup = |v: &Vec<Option<Buf<'g>>>| -> Result<Vec<Option<Buf<'g>>>> {
                v.iter().map(|b| b.as_ref().map(|b| gpu.alloc(MemKind::Device, b.size / ns, 256)).transpose().map_err(Into::into)).collect()
            };
            let gdn = dup(&self.rec_state)?;
            let conv = dup(&self.conv_state)?;
            let ple = gpu.alloc(MemKind::Device, self.ssz(&self.ple_hist), 256)?;
            let ck: Ckpt<'g> = unsafe { std::mem::transmute(Ckpt { pos: 0, history: vec![], media: vec![], gdn, conv, ple, seq: 0, ikr: vec![], valid: false, used: 0 }) };
            self.ckpt.slots.push(ck);
            return Ok(self.ckpt.slots.len() - 1);
        }
        Ok((0..self.ckpt.slots.len()).min_by_key(|&i| self.ckpt.slots[i].used).unwrap())
    }

    /// The indexer raw-key ring rows of the open block before `pos` per attention layer (ring mode; empty else): read
    /// (`put` None) or written back.
    fn ikr_open_block(&self, put: Option<&[Vec<u8>]>) -> Result<Vec<Vec<u8>>> {
        if kv_cpu_mode() == KvMode::Gpu {
            return Ok(vec![]);
        }
        let ratio = self.m.cfg.indexer_compress_ratio as usize;
        let pos = self.pos as usize;
        let row = 128 * 2;
        let mut out = vec![];
        for (j, b) in self.ikraw.iter().flatten().enumerate() {
            let base = self.sp(b) as *mut u8;
            let mut v = vec![];
            for p in pos - pos % ratio..pos {
                let at = unsafe { base.add((p % IKRAW_RING) * row) };
                match put {
                    None => v.extend_from_slice(unsafe { std::slice::from_raw_parts(at, row) }),
                    Some(saved) => {
                        let src = &saved[j][(p - (pos - pos % ratio)) * row..][..row];
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), at, row) };
                    }
                }
            }
            out.push(v);
        }
        Ok(out)
    }

    fn ckpt_copy(&self, i: usize, save: bool) -> Result<()> {
        let ck = &self.ckpt.slots[i];
        let pairs = self.rec_state.iter().zip(&ck.gdn).chain(self.conv_state.iter().zip(&ck.conv));
        for (live, saved) in pairs {
            if let (Some(a), Some(b)) = (live, saved) {
                if save { self.list.copy(b.ptr, self.sp(a), b.size, None, &[])? } else { self.list.copy(self.sp(a), b.ptr, b.size, None, &[])? }
            }
        }
        if save {
            self.list.copy(ck.ple.ptr, self.sp(&self.ple_hist), ck.ple.size, None, &[])?;
        } else {
            self.list.copy(self.sp(&self.ple_hist), ck.ple.ptr, ck.ple.size, None, &[])?;
        }
        Ok(self.list.host_sync()?)
    }

    /// Saves the current state (pos, history) as a checkpoint, unless one already holds this exact history.
    pub fn save_checkpoint(&mut self) -> Result<()> {
        if self.history.is_empty() || self.ckpt.slots.iter().any(|c| c.valid && c.seq == self.seq && c.history == self.history) {
            return Ok(());
        }
        let i = self.ckpt_slot()?;
        self.ckpt_copy(i, true)?;
        let ikr = self.ikr_open_block(None)?;
        self.ckpt.slots[i].ikr = ikr;
        self.ckpt.clock += 1;
        let (pos, history, clock) = (self.pos, self.history.clone(), self.ckpt.clock);
        let media = media_in(&self.req_media, history.len());
        let ck = &mut self.ckpt.slots[i];
        ck.pos = pos;
        ck.history = history;
        ck.media = media;
        ck.seq = self.seq;
        ck.valid = true;
        ck.used = clock;
        Ok(())
    }

    /// The usable checkpoint covering the longest proper prefix of `ids`: (slot, tokens).
    fn ckpt_lookup(&self, ids: &[u32]) -> Option<(usize, usize)> {
        self.ckpt
            .slots
            .iter()
            .enumerate()
            .filter(|(_, c)| c.valid && c.seq == self.seq && c.history.len() < ids.len() && ids.starts_with(&c.history) && self.history.starts_with(&c.history))
            // the same images: in the request and in the KV the engine holds
            .filter(|(_, c)| media_in(&self.req_media, c.history.len()) == c.media && media_in(&self.cur_media, c.history.len()) == c.media)
            .max_by_key(|(_, c)| c.history.len())
            .map(|(i, c)| (i, c.history.len()))
    }

    /// Tokens of `ids` a checkpoint covers (0 if none; set_media first for prompts with images).
    pub fn cached_prefix(&self, ids: &[u32]) -> usize {
        self.ckpt_lookup(ids).map_or(0, |(_, n)| n)
    }

    /// Clears the fixed-size state (GDN, conv, PLE ring) and rewinds to position 0; the KV keeps its contents (only
    /// read below pos) so checkpoints whose history the next prefill repeats stay usable. Q4_FILL set: full reset().
    fn reset_state(&mut self) -> Result<()> {
        if std::env::var("Q4_FILL").is_ok() {
            return self.reset();
        }
        for b in self.conv_state.iter().chain(&self.rec_state).flatten() {
            self.list.fill(self.sp(b), 0, self.ssz(b))?;
        }
        self.list.fill(self.sp(&self.ple_hist), 0, self.ssz(&self.ple_hist))?;
        self.list.host_sync()?;
        self.pos = 0;
        self.history.clear();
        Ok(())
    }

    /// Prefills `ids` (the whole prompt) from the longest usable checkpoint and saves checkpoints at `save_at` (a
    /// prompt position, e.g. before the generation prompt) and every Q4_CKPT_EVERY tokens (default 16384) of long
    /// prompts. With MTP the MTP layer runs over every chunk (as prefill_mtp). Returns (greedy token after the
    /// prompt, MTP draft or 0, reused tokens).
    pub fn prefill_cached(&mut self, ids: &[u32], save_at: Option<usize>) -> Result<(u32, u32, usize)> {
        let mut plan = self.prefill_plan(ids, save_at)?;
        Ok(self.prefill_run(&mut plan, usize::MAX)?.expect("every chunk run"))
    }

    /// prefill_cached in steps (continuous batching interleaves the chunks with decode steps): restores the
    /// longest usable checkpoint (or clears the state) and plans the chunks; prefill_run runs them.
    pub fn prefill_plan(&mut self, ids: &[u32], save_at: Option<usize>) -> Result<PrefillPlan> {
        let m_max = self.prefill.as_ref().map(|p| p.m_max).context("prefill not enabled")?;
        self.offload_prepare(true)?;
        let reused = match self.ckpt_lookup(ids) {
            Some((i, n)) => {
                self.ckpt_copy(i, false)?;
                self.ckpt.clock += 1;
                let clock = self.ckpt.clock;
                let ck = &mut self.ckpt.slots[i];
                ck.used = clock;
                self.pos = ck.pos;
                self.history = ck.history.clone();
                // the open block's indexer raw keys (ring mode)
                let ikr = std::mem::take(&mut self.ckpt.slots[i].ikr);
                self.ikr_open_block(Some(&ikr))?;
                self.ckpt.slots[i].ikr = ikr;
                n
            }
            None => {
                self.reset_state()?;
                0
            }
        };
        let every: usize = std::env::var("Q4_CKPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
        let mut saves: Vec<usize> = (1..).map(|k| k * every).take_while(|&p| p < ids.len()).collect();
        saves.extend(save_at);
        saves.retain(|&p| p > reused && p < ids.len());
        saves.sort_unstable();
        saves.dedup();
        // chunks of the rest, with a boundary at every save point
        let mut bounds = vec![];
        let mut a = reused;
        for stop in saves.iter().cloned().chain(std::iter::once(ids.len())) {
            while a < stop {
                let b = (a + m_max).min(stop);
                bounds.push((a, b));
                a = b;
            }
        }
        Ok(PrefillPlan { ids: ids.to_vec(), bounds, saves, done: 0, reused })
    }

    /// Runs up to `chunks` chunks of a prefill plan; at its end returns (greedy token after the prompt, MTP draft or
    /// 0, reused tokens).
    pub fn prefill_run(&mut self, p: &mut PrefillPlan, chunks: usize) -> Result<Option<(u32, u32, usize)>> {
        let mtp = self.mtp.is_some();
        let (mut next, mut draft) = (0, 0);
        let mut ran = 0;
        if self.off.is_some() && chunks == usize::MAX {
            // MoE offload: the chunks up to each save point in one call (layer-grouped: each cold expert read once
            // per segment, not once per chunk; with MTP the MTP layer over every chunk)
            while p.done < p.bounds.len() {
                let a = p.bounds[p.done].0;
                let mut e = p.done;
                while e + 1 < p.bounds.len() && p.saves.binary_search(&p.bounds[e].1).is_err() {
                    e += 1;
                }
                let b = p.bounds[e].1;
                let after = if e + 1 < p.bounds.len() { Some(p.ids[b]) } else { None };
                (next, draft) = self.prefill_seg(&p.ids[a..b], mtp.then_some(after))?;
                if p.saves.binary_search(&b).is_ok() {
                    self.save_checkpoint()?;
                }
                p.done = e + 1;
            }
            self.cur_media = self.req_media.clone();
            return Ok(Some((next, draft, p.reused)));
        }
        while p.done < p.bounds.len() && ran < chunks {
            let (a, b) = p.bounds[p.done];
            let last = p.done + 1 == p.bounds.len();
            next = self.prefill_chunk(&p.ids[a..b], last)?;
            if mtp {
                let mut nx: Vec<u32> = p.ids[a + 1..b].to_vec();
                nx.push(if last { next } else { p.ids[b] });
                draft = self.mtp_chunk(&nx, last)?;
            }
            if p.saves.binary_search(&b).is_ok() {
                self.save_checkpoint()?;
            }
            p.done += 1;
            ran += 1;
        }
        if p.done < p.bounds.len() {
            return Ok(None);
        }
        self.cur_media = self.req_media.clone();
        Ok(Some((next, draft, p.reused)))
    }
}

/// A prompt prefill planned in chunks (Engine::prefill_plan / prefill_run).
pub struct PrefillPlan {
    ids: Vec<u32>,
    bounds: Vec<(usize, usize)>,
    saves: Vec<usize>,
    done: usize,
    pub reused: usize,
}

impl PrefillPlan {
    /// Chunks not yet run.
    pub fn remaining(&self) -> usize {
        self.bounds.len() - self.done
    }
}

/// Image spans starting below `len`, as (start, tokens, hash).
fn media_in(m: &[(usize, usize, usize, u64)], len: usize) -> Vec<(usize, usize, u64)> {
    m.iter().filter(|x| x.0 < len).map(|x| (x.0, x.1, x.3)).collect()
}
