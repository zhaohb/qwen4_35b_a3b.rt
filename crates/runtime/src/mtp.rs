//! P8 MTP head (vLLM qwen4_exp MTP): the backbone's pre-final-mixer streams R[hc][H] at position p and the
//! embedding of the token at p + 1 are fused (pre_fc_norm_embedding -> fc_embedding; pre_fc_norm_hidden over the
//! whole hc*H vector -> fc_hidden per stream; embedding added to every stream), then one decoder layer with an
//! attention layer's tensors (`mtp.layers.0`, run as layer index `nl`, with its own KV / indexer caches), the MTP
//! hyper-connection mixer and the shared head. Runs on the decode kernels, in its own recorded list, without the
//! CPU split; uses the decode scratch buffers (the next target step re-embeds).
use super::*;

pub struct Mtp<'g> {
    kern: std::collections::HashMap<&'static str, Kernel<'g>>,
    _module: Module<'g>,
    pub(super) reg: Option<CmdList<'g>>,
    /// The draft vocabulary the recorded list was emitted with.
    reg_dv: u32,
}

/// Result of Engine::spec_step.
pub struct SpecStep {
    /// Tokens emitted by the step (1 ..= drafts + 1).
    pub out: Vec<u32>,
    /// The MTP draft after the last emitted token (0 after a stop token).
    pub d1: u32,
    pub drafts: usize,
    pub accepted: usize,
    pub lookup: bool,
}

impl<'g> Engine<'g> {
    /// Loads the MTP kernels and allocates the MTP layer's caches and scratch.
    pub fn enable_mtp(&mut self) -> Result<()> {
        anyhow::ensure!(self.w.dense.contains_key("mtp.fc_embedding.weight"), "the checkpoint has no MTP weights");
        let gpu = self.gpu;
        let c = self.m.cfg.clone();
        // OpenVINO's int8 head has a zero point per row: the draft head's Q4A build takes it
        let module = if self.w.q4a.is_empty() { gpu.module(kernels::QWEN4_MTP, "qwen4_mtp")? } else { gpu.module(kernels::QWEN4_MTP_Q4A, "qwen4_mtp_q4a")? };
        let mut kern = std::collections::HashMap::new();
        for n in ["mtp_embed", "mtp_combine", "draft_head_amax"] {
            kern.insert(n, module.kernel(n)?);
        }
        let (h, hc) = (c.hidden_size as usize, c.hc_count as usize);
        let (nkv, hd) = (c.num_key_value_heads as usize, c.head_dim as usize);
        let max_ctx = self.max_ctx;
        self.conv_state.push(None);
        self.rec_state.push(None);
        let ns = self.nseq;
        match kv_cpu_mode() {
            KvMode::Gpu => {
                self.kcache.push(Some(gpu.alloc(MemKind::Device, ns * max_ctx * nkv * kv_row_bytes(hd), 256)?));
                self.vcache.push(Some(gpu.alloc(MemKind::Device, ns * max_ctx * nkv * kv_row_bytes(hd), 256)?));
            }
            mode => {
                // the MTP layer's KV in a host store too (index nl)
                let kv = self.kv.as_ref().unwrap();
                kv.add_layer(self.m.layers.len())?;
                kv.ensure_pers(gpu, 1)?;
                let kind = if mode == KvMode::CpuCheck { MemKind::Shared } else { MemKind::Device };
                let n = if mode == KvMode::CpuCheck { ns * max_ctx * nkv * kv_row_bytes(hd) } else { 0 };
                if n > 0 {
                    self.kcache.push(Some(gpu.alloc(kind, n, 256)?));
                    self.vcache.push(Some(gpu.alloc(kind, n, 256)?));
                } else {
                    self.kcache.push(None);
                    self.vcache.push(None);
                }
            }
        }
        self.ikraw.push(Some(ikraw_alloc(gpu, ns, max_ctx)?));
        self.ikc.push(Some(gpu.alloc(MemKind::Device, ns * (max_ctx / 4 + 1) * 128 * 2, 256)?));
        for (name, bytes) in [("draft_ps", 65536 * 4), ("mtp_e", h * 2), ("mtp_en", h * 2), ("mtp_E", h * 2), ("mtp_Rn", hc * h * 2), ("mtp_Y", hc * h * 2), ("mtp_R", hc * h * 2)] {
            self.bufs.insert(name, gpu.alloc(MemKind::Shared, bytes, 256)?);
        }
        let kern: std::collections::HashMap<&'static str, Kernel<'g>> = unsafe { std::mem::transmute(kern) };
        let module: Module<'g> = unsafe { std::mem::transmute(module) };
        self.mtp = Some(Mtp { kern, _module: module, reg: None, reg_dv: 0 });
        self.reset()?;
        Ok(())
    }

    /// The draft's argmax over the reduced vocabulary (the `draft_dv` low ids + the control tokens; 0 = all)
    /// of the MTP mixer output in `mixed`, into amax[0].
    pub(super) fn draft_head(&self) -> Result<()> {
        let c = &self.m.cfg;
        let hq = self.head_i8.as_ref().context("the draft head needs the int8 head")?;
        let dv = self.draft_dv.get();
        self.draft_dv_last.set(dv);
        let (s2, e2) = (tokenizer_endoftext(), tokenizer_first_unused());
        let (n1, n2) = if dv == 0 || dv >= s2 { (e2, 0) } else { (dv, e2 - s2) };
        let ng = (n1 + n2).div_ceil(16);
        let mut args = vec![Arg::Ptr(hq.q.ptr), Arg::Ptr(hq.scale.ptr), self.p("mixed"), Arg::U32(n1), Arg::U32(s2), Arg::U32(n2), Arg::U32(c.hidden_size), self.p("amax_v"), self.p("amax_i"), self.p("draft_ps")];
        if let Some(z) = &hq.zp {
            args.push(Arg::Ptr(z.ptr));
        }
        self.mlaunch("draft_head_amax", &args, ng, 256)?;
        self.launch("argmax_final", &[self.p("amax_v"), self.p("amax_i"), Arg::U32(ng), self.p("amax")], 1, 1024)
    }

    /// The last draft's probability under the draft head's (reduced-vocabulary) softmax: 1 / sum_g s_g e^(m_g - M).
    pub fn draft_prob(&self) -> f32 {
        let dv = self.draft_dv_last.get();
        let (s2, e2) = (tokenizer_endoftext(), tokenizer_first_unused());
        let n = if dv == 0 || dv >= s2 { e2 } else { dv + e2 - s2 };
        let ng = n.div_ceil(16) as usize;
        let mv = &self.bufs["amax_v"].as_slice::<f32>()[..ng];
        let ps = &self.bufs["draft_ps"].as_slice::<f32>()[..ng];
        let mx = mv.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = mv.iter().zip(ps).map(|(&m, &s)| s * (m - mx).exp()).sum();
        1.0 / z
    }

    /// The draft rows of the next verify after `cur` (the last emitted token, not yet run) and `d1` (its MTP draft):
    /// prompt lookup first (the last n tokens of history + cur, n = Q4_LOOKUP_N default 3, matched at their most
    /// recent earlier occurrence; used when its continuation starts with d1, then extended up to `kmax` drafts;
    /// Q4_LOOKUP=0 off), else the MTP chain while the last draft's probability >= tau, up to `k` drafts.
    /// Returns ([cur, drafts..], drafts came from the lookup).
    pub fn drafts(&mut self, cur: u32, d1: u32, k: usize, kmax: usize, tau: f32) -> Result<(Vec<u32>, bool)> {
        let mut toks = vec![cur, d1];
        if std::env::var("Q4_LOOKUP").map_or(true, |v| v != "0") && kmax > 1 {
            let n: usize = std::env::var("Q4_LOOKUP_N").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let h = &self.history;
            if h.len() + 1 > n {
                let key: Vec<u32> = h[h.len() + 1 - n..].iter().cloned().chain(std::iter::once(cur)).collect();
                // most recent i with h[i - n .. i] == key and a continuation h[i] (i < len)
                let mut i = h.len();
                while i > n {
                    i -= 1;
                    if h[i - n..i] == key[..] {
                        break;
                    }
                }
                if i > n || (i == n && h[..n] == key[..]) {
                    if i < h.len() && h[i] == d1 {
                        let ext = &h[i + 1..h.len().min(i + kmax)];
                        if !ext.is_empty() {
                            toks.extend_from_slice(ext);
                            return Ok((toks, true));
                        }
                    }
                }
            }
        }
        if self.policy.on {
            return self.policy_drafts(toks, k);
        }
        let mut p_last = self.draft_prob();
        while toks.len() <= k && p_last >= tau {
            self.mtp_save_hidden()?; // the MTP layer's streams continue the draft chain
            let pos = self.pos + toks.len() as u32 - 2;
            let d = self.mtp_step(*toks.last().unwrap(), pos)?;
            p_last = self.draft_prob();
            toks.push(d);
        }
        Ok((toks, false))
    }

    /// The MTP drafts chosen by the policy (crate::engine::policy): [cur] alone = run a plain decode step.
    fn policy_drafts(&mut self, mut toks: Vec<u32>, k: usize) -> Result<(Vec<u32>, bool)> {
        let p1 = self.draft_prob();
        self.policy.probs = vec![p1];
        let k = k.min(policy::MAX_DRAFTS);
        if let Some(m) = self.policy.probe(k) {
            // refresh a step size's cost
            if m == 0 {
                self.policy.probs.clear();
                toks.truncate(1);
                return Ok((toks, false));
            }
            while toks.len() <= m {
                let d = self.draft_next(&toks)?;
                self.policy.probs.push(self.draft_prob());
                toks.push(d);
            }
            return Ok((toks, false));
        }
        let a1 = self.policy.chance(1, p1);
        if self.policy.plain_better(a1) {
            self.policy.probs.clear();
            toks.truncate(1);
            return Ok((toks, false));
        }
        let (mut e, mut chain) = (1.0 + a1, a1);
        while toks.len() <= k && self.policy.worth_drafting(toks.len() - 1, e, chain) {
            let t0 = std::time::Instant::now();
            let d = self.draft_next(&toks)?;
            self.policy.record_draft_time(t0.elapsed().as_secs_f64() * 1e3);
            let p = self.draft_prob();
            let a = self.policy.chance(toks.len(), p);
            if !self.policy.worth_verifying(toks.len() - 1, e, chain, a) {
                break;
            }
            toks.push(d);
            self.policy.probs.push(p);
            e += chain * a;
            chain *= a;
        }
        Ok((toks, false))
    }

    /// Draft vocabulary from the recent tokens (unless Q4_DRAFT_VOCAB fixes it): the low 32768 ids cover English
    /// and code, CJK text is mostly in 65536 .. 131072 (Chinese prose: accept 0.24 -> 0.44 with 131072 ids), so text
    /// with many ids >= 32768 drafts over 131072 (one draft 2.4 -> 4.1 ms). Hysteresis 30% / 15% of the last 256.
    fn adapt_draft_vocab(&mut self) {
        if std::env::var("Q4_DRAFT_VOCAB").is_ok() {
            return;
        }
        let h = &self.history[self.history.len().saturating_sub(256)..];
        if h.len() < 16 {
            return;
        }
        let hi = h.iter().filter(|&&t| (32768..tokenizer_endoftext()).contains(&t)).count() as f64 / h.len() as f64;
        let dv = self.draft_dv.get();
        if dv == 32768 && hi > 0.30 {
            self.draft_dv.set(131072);
        } else if dv == 131072 && hi < 0.15 {
            self.draft_dv.set(32768);
        }
    }

    /// The MTP draft after toks' last draft (the chain continues from the MTP layer's streams).
    fn draft_next(&mut self, toks: &[u32]) -> Result<u32> {
        self.mtp_save_hidden()?;
        let pos = self.pos + toks.len() as u32 - 2;
        self.mtp_step(*toks.last().unwrap(), pos)
    }

    /// One speculative step after `cur` (emitted, not yet run) with its MTP draft `d1`: drafts, verify, keep and
    /// the MTP catch-up, or (policy) a plain decode step when no draft pays. The step's cost and the drafts'
    /// outcomes feed the policy.
    pub fn spec_step(&mut self, cur: u32, d1: u32, k: usize, kmax: usize, tau: f32) -> Result<SpecStep> {
        let t0 = std::time::Instant::now();
        let timing = std::env::var("Q4_SPEC_TIMES").is_ok_and(|v| v == "1");
        let mut tl = t0;
        let mut mark = |e: &Self, name: &'static str| {
            if timing {
                let now = std::time::Instant::now();
                let mut st = e.spec_times.borrow_mut();
                let v = st.entry(name).or_insert((0, 0.0));
                v.0 += 1;
                v.1 += (now - tl).as_secs_f64() * 1e3;
                tl = now;
            }
        };
        self.adapt_draft_vocab();
        let (toks, lookup) = self.drafts(cur, d1, k, kmax, tau)?;
        mark(self, "drafts");
        if toks.len() == 1 {
            let t = self.step(cur)?;
            mark(self, "plain step");
            self.mtp_save_hidden()?;
            let d1 = self.mtp_step(t, self.pos - 1)?;
            mark(self, "plain: mtp step");
            self.policy.record(0, t0.elapsed().as_secs_f64() * 1e3, 0);
            return Ok(SpecStep { out: vec![t], d1, drafts: 0, accepted: 0, lookup });
        }
        let o = self.verify(&toks)?;
        mark(self, if toks.len() == 2 { "verify 2 rows" } else { "verify 3+ rows" });
        let mut r = 1;
        while r < toks.len() && o[r - 1] == toks[r] {
            r += 1;
        }
        self.keep(r, toks.len())?;
        mark(self, "keep");
        let out = o[..r].to_vec();
        let last = out[r - 1];
        let d1 = if out.iter().any(|&t| t == tokenizer_im_end() || t == tokenizer_endoftext()) {
            0
        } else {
            // every kept row writes its MTP KV; the last row's MTP output is the next draft
            let mut ids: Vec<u32> = toks[1..r].to_vec();
            ids.push(last);
            let d = self.mtp_catchup(&ids)?;
            mark(self, "mtp catchup");
            d
        };
        if lookup || !self.policy.on {
            self.policy.probs.clear();
        } else {
            self.policy.record(toks.len() - 1, t0.elapsed().as_secs_f64() * 1e3, r - 1);
        }
        Ok(SpecStep { out, d1, drafts: toks.len() - 1, accepted: r - 1, lookup })
    }

    fn mlaunch(&self, name: &'static str, args: &[Arg], groups: u32, wg: u32) -> Result<()> {
        let k = &self.mtp.as_ref().unwrap().kern[name];
        k.set_group_size(wg, 1, 1)?;
        k.set_args(args)?;
        self.target().launch(k, [groups, 1, 1], None, &[])?;
        dbg_sync(self.target(), self.recording.get(), name, args, groups)
    }

    /// Saves the backbone streams R (call right after the target step at position p) for the next mtp_step.
    pub fn mtp_save_hidden(&mut self) -> Result<()> {
        let n = self.bufs["R"].size.min(self.bufs["mtp_R"].size);
        self.list.copy(self.bufs["mtp_R"].ptr, self.bufs["R"].ptr, n, None, &[])?;
        Ok(self.list.host_sync()?)
    }

    /// One MTP step at position `pos` for `token` (the token at pos, i.e. the target's output for pos - 1), from
    /// the streams saved by mtp_save_hidden; returns the draft for pos + 1. Writes the MTP layer's KV at pos.
    pub fn mtp_step(&mut self, token: u32, pos: u32) -> Result<u32> {
        // (the draft chain can run past the context)
        anyhow::ensure!((pos as usize) < self.max_ctx, "MTP step at position {pos}: context full");
        self.ensure_grid(pos as usize);
        let c = self.m.cfg.clone();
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
        // the embedding in process memory: the token's row staged (the next target step stages its own)
        if let Some(row) = self.emb_row(token) {
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), self.bufs["emb_stage"].ptr as *mut u8, row.len()) };
        }
        self.offload_prepare(false)?;
        if let Some(o) = self.off.as_ref() {
            o.begin_step(&[token], &[self.m.layers.len()]);
        }
        // the MTP list runs without the CPU split (its split points belong to the decode list)
        let split = self.split.take();
        let r = (|| -> Result<()> {
            if dbg_on() {
                self.emit_mtp()?;
                return Ok(self.list.host_sync()?);
            }
            if self.mtp.as_ref().unwrap().reg_dv != self.draft_dv.get() {
                self.mtp.as_mut().unwrap().reg = None; // re-record with the other draft vocabulary
            }
            if self.mtp.as_ref().unwrap().reg.is_none() {
                let saved = self.reg.take();
                self.reg = Some(self.gpu.list(true)?);
                self.recording.set(true);
                let e = self.emit_mtp();
                self.recording.set(false);
                let l = self.reg.take().unwrap();
                self.reg = saved;
                e?;
                l.close()?;
                self.mtp.as_mut().unwrap().reg = Some(l);
                self.mtp.as_mut().unwrap().reg_dv = self.draft_dv.get();
            }
            self.draft_dv_last.set(self.mtp.as_ref().unwrap().reg_dv);
            self.gpu.submit(self.mtp.as_ref().unwrap().reg.as_ref().unwrap(), &self.fence)?;
            // the MTP layer's handoffs (CPU KV, experts)
            let nt = self.m.layers.len();
            let _ = &c;
            self.serve_handoffs(Rows::Decode, nt..nt + 1)?;
            self.fence.wait().map_err(|e| anyhow::anyhow!("{e} (MTP step, slot {}, pos {})", self.seq, self.pos))?;
            self.fence.reset()?;
            self.reset_handoff_events()?;
            Ok(())
        })();
        self.split = split;
        r?;
        self.nan_check("mtp step");
        Ok(self.bufs["amax"].as_slice::<u32>()[0])
    }

    fn emit_mtp(&self) -> Result<()> {
        let c = self.m.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let eps = c.rms_norm_eps as f32;
        let rot = (c.head_dim as f64 * c.partial_rotary_factor) as u32;
        let l = self.m.layers.len();
        let p = "mtp.layers.0";
        // fusion
        if self.emb_cpu.is_some() {
            // the row staged by mtp_step (emb_ctl: token 0)
            self.mlaunch("mtp_embed", &[self.p("emb_stage"), self.p("mtp_e"), Arg::U32(h), self.p("emb_ctl")], h.div_ceil(256), 256)?;
        } else {
            self.mlaunch("mtp_embed", &[self.wp("model.language_model.embed_tokens.weight")?, self.p("mtp_e"), Arg::U32(h), self.p("ctl")], h.div_ceil(256), 256)?;
        }
        self.rmsnorm(self.p("mtp_e"), self.wp("mtp.pre_fc_norm_embedding.weight")?, self.p("mtp_en"), 1, h, false)?;
        self.gemv(self.wp("mtp.fc_embedding.weight")?, self.p("mtp_en"), self.p("mtp_E"), h, h)?;
        self.rmsnorm(self.p("mtp_R"), self.wp("mtp.pre_fc_norm_hidden.weight")?, self.p("mtp_Rn"), 1, hc * h, false)?;
        for s in 0..hc {
            self.gemv(self.wp("mtp.fc_hidden.weight")?, self.ps("mtp_Rn", s * h), self.ps("mtp_Y", s * h), h, h)?;
        }
        self.mlaunch("mtp_combine", &[self.p("mtp_E"), self.p("mtp_Y"), self.p("R"), Arg::U32(h), Arg::U32(hc)], (h * hc).div_ceil(256), 256)?;
        // the decoder layer on R, as an attention layer of the backbone
        self.hc_norm(&format!("{p}.attn_hyper_connection"))?;
        self.hc_pre(&format!("{p}.attn_hyper_connection"), true)?;
        self.attn(p, l, rot, eps)?;
        self.inject_norm(self.out_sk, "o", Some(&format!("{p}.mlp_hyper_connection")))?;
        self.hc_pre(&format!("{p}.mlp_hyper_connection"), true)?;
        self.moe(p, l)?;
        if self.combine_in_inject {
            self.inject_norm_moe(Some("mtp.hyper_connection_mixer"))?;
        } else {
            self.inject_norm(0, "moe_out", Some("mtp.hyper_connection_mixer"))?;
        }
        // mixer + shared head + argmax
        self.hc_pre("mtp.hyper_connection_mixer", false)?;
        match &self.head_i8 {
            Some(_) => self.draft_head()?,
            None => {
                self.gemv(self.wp("lm_head.weight")?, self.p("mixed"), self.p("logits"), c.vocab_size, h)?;
                self.launch("argmax", &[self.p("logits"), Arg::U32(tokenizer_first_unused()), self.p("ctl"), self.p("amax")], 1, 1024)?;
            }
        }
        let _ = eps;
        Ok(())
    }
}
