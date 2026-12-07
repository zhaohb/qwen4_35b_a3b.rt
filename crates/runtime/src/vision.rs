//! P7 vision tower (transformers 5.26 Qwen4MoeVisionModel, bf16): patch embedding (the Conv3d as a GEMM over the
//! preprocessed 1536-value patches) + the bilinearly resampled learned position table, 27 blocks (LayerNorm ->
//! qkv -> axial RoPE -> bidirectional attention -> proj -> residual; LayerNorm -> fc1 -> gelu_tanh -> fc2 ->
//! residual), then the merger (LayerNorm, 2 x 2 patches -> 4608 -> fc1 -> GELU -> fc2 -> 2048): the embeddings of
//! the image's <|image_pad|> tokens, in `vis_emb` rows. Linear layers: the prefill module's DPAS GEMM (fp32 out)
//! then v_linear_out (bias, activation, residual, one bf16 rounding). Needs enable_prefill.
use super::*;

const VD: u32 = 1152; // hidden
const NH: u32 = 16;
const HD: u32 = 72;
const FF: u32 = 4304;
const FFP: u32 = 4320; // fc2's K, padded to the GEMM's 32-k step by the loader
const MRG: u32 = 4608; // 2 x 2 merged patches
const PD: u32 = 1536; // patch values
const DEPTH: usize = 27;
const ACT_NONE: u32 = 0;
const ACT_GELU_TANH: u32 = 1;
const ACT_GELU_ERF: u32 = 2;

pub struct Vision<'g> {
    kern: std::collections::HashMap<&'static str, Kernel<'g>>,
    _module: Module<'g>,
    bufs: std::collections::HashMap<&'static str, Buf<'g>>,
    /// Most patches of one image.
    pub cap: usize,
    out_dim: u32,
}

impl<'g> Engine<'g> {
    /// Loads the vision kernels and allocates the tower's buffers for images of up to `max_patches` patches.
    pub fn enable_vision(&mut self, max_patches: usize) -> Result<()> {
        anyhow::ensure!(self.w.dense.contains_key("model.visual.patch_embed.proj.weight"), "the checkpoint has no vision tower (or Q4_VISION=0)");
        anyhow::ensure!(self.prefill.is_some(), "the vision tower needs enable_prefill (its GEMMs)");
        let gpu = self.gpu;
        let module = gpu.module(kernels::QWEN4_VISION, "qwen4_vision")?;
        let mut kern = std::collections::HashMap::new();
        for n in ["v_linear_out", "v_layernorm", "v_pos_add", "v_rope_split", "v_attn", "v_attn_dpas"] {
            kern.insert(n, module.kernel(n)?);
        }
        let n = max_patches.div_ceil(4) * 4;
        let (vd, hd, nh) = (VD as usize, HD as usize, NH as usize);
        let out_dim = self.m.cfg.hidden_size;
        let mut bufs = std::collections::HashMap::new();
        for (name, bytes, kind) in [
            ("x", n * PD as usize * 2, MemKind::Shared),
            ("cs", n * hd * 4, MemKind::Shared),
            ("sn", n * hd * 4, MemKind::Shared),
            ("tap_i", n * 16, MemKind::Shared),
            ("tap_w", n * 16, MemKind::Shared),
            ("h", n * vd * 2, MemKind::Device),
            ("ln", n * vd * 2, MemKind::Device),
            ("qkv", n * 3 * vd * 2, MemKind::Device),
            ("q", nh * n * hd * 2, MemKind::Device),
            ("k", nh * n * hd * 2, MemKind::Device),
            ("v", nh * n * hd * 2, MemKind::Device),
            ("att", n * vd * 2, MemKind::Device),
            ("mid", n * FFP as usize * 2, MemKind::Device),
            ("part", n * MRG as usize * 4, MemKind::Device),
            ("m1", n / 4 * MRG as usize * 2, MemKind::Device),
            ("emb", n / 4 * out_dim as usize * 2, MemKind::Shared),
        ] {
            bufs.insert(name, gpu.alloc(kind, bytes, 256)?);
        }
        // fc1's padded columns stay zero (fc2 reads K = 4320)
        self.list.fill(bufs["mid"].ptr, 0, bufs["mid"].size)?;
        self.list.host_sync()?;
        let kern: std::collections::HashMap<&'static str, Kernel<'g>> = unsafe { std::mem::transmute(kern) };
        let module: Module<'g> = unsafe { std::mem::transmute(module) };
        let bufs: std::collections::HashMap<&'static str, Buf<'g>> = unsafe { std::mem::transmute(bufs) };
        self.vis = Some(Vision { kern, _module: module, bufs, cap: max_patches, out_dim });
        Ok(())
    }

    fn vlaunch(&self, name: &'static str, args: &[Arg], groups: u32, wg: u32) -> Result<()> {
        let k = &self.vis.as_ref().unwrap().kern[name];
        k.set_group_size(wg, 1, 1)?;
        k.set_args(args)?;
        Ok(self.target().launch(k, [groups, 1, 1], None, &[])?)
    }

    fn vb(&self, name: &str) -> Arg {
        Arg::Ptr(self.vis.as_ref().unwrap().bufs[name].ptr)
    }

    /// out = act(x W^T + b) (+ res) for t rows: x / out / res bf16 with row strides ldx / ldo.
    #[allow(clippy::too_many_arguments)]
    fn vlinear(&self, p: &str, x: Arg, ldx: u32, n: u32, k: u32, t: u32, out: Arg, ldo: u32, res: Option<Arg>, act: u32) -> Result<()> {
        let pf = self.prefill.as_ref().unwrap();
        let _ = pf;
        self.gemm_f32_raw(self.wp(&format!("{p}.weight"))?, n, k, x, ldx, t, self.vb("part"), n)?;
        let nt = n as u64 * t as u64;
        self.vlaunch(
            "v_linear_out",
            &[self.vb("part"), Arg::U32(n), self.wp(&format!("{p}.bias"))?, out, Arg::U32(ldo), res.unwrap_or(Arg::Ptr(std::ptr::null())), Arg::U32(n), Arg::U32(t), Arg::U32(act)],
            nt.div_ceil(256) as u32,
            256,
        )
    }

    fn vnorm(&self, p: &str, x: Arg, ldx: u32, y: Arg, ldy: u32, d: u32, t: u32) -> Result<()> {
        self.vlaunch("v_layernorm", &[x, Arg::U32(ldx), self.wp(&format!("{p}.weight"))?, self.wp(&format!("{p}.bias"))?, y, Arg::U32(ldy), Arg::U32(d), Arg::F32(1e-6)], t, 256)
    }

    /// Runs the vision tower on a preprocessed image; its `n_tokens` embeddings land in the first rows of the
    /// tower's `emb` buffer (vision_embeddings()). With `dump`: (patch embed + position, block 0 output) as f32.
    pub fn vision_encode(&mut self, img: &vision::Image, dump: bool) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let cap = self.vis.as_ref().context("vision not enabled")?.cap;
        let t = img.n_patches();
        anyhow::ensure!(t <= cap, "image has {t} patches, the tower takes {cap} (Q4_VISION_MAX_PATCHES)");
        let (gh, gw) = (img.grid[1], img.grid[2]);
        {
            let vis = self.vis.as_mut().unwrap();
            let x = vis.bufs.get_mut("x").unwrap().as_slice_mut::<u16>();
            for (d, &v) in x.iter_mut().zip(&img.patches) {
                *d = crate::cpu::bf16_round(v);
            }
            let (cs, sn) = vision::vit_rope(gh, gw, HD as usize, 10000.0);
            vis.bufs.get_mut("cs").unwrap().as_slice_mut::<f32>()[..cs.len()].copy_from_slice(&cs);
            vis.bufs.get_mut("sn").unwrap().as_slice_mut::<f32>()[..sn.len()].copy_from_slice(&sn);
            let side = (self.w.dense["model.visual.pos_embed.weight"].bytes as f64 / (VD as f64 * 2.0)).sqrt() as usize;
            let (ti, tw) = vision::pos_taps(gh, gw, side);
            let fi: Vec<u32> = ti.iter().flatten().cloned().collect();
            let fw: Vec<f32> = tw.iter().flatten().cloned().collect();
            vis.bufs.get_mut("tap_i").unwrap().as_slice_mut::<u32>()[..fi.len()].copy_from_slice(&fi);
            vis.bufs.get_mut("tap_w").unwrap().as_slice_mut::<f32>()[..fw.len()].copy_from_slice(&fw);
        }
        let tt = t as u32;
        let p = "model.visual";
        // patch embedding (Conv3d with kernel = stride: a linear layer over the 1536 patch values) + positions
        self.vlinear(&format!("{p}.patch_embed.proj"), self.vb("x"), PD, VD, PD, tt, self.vb("h"), VD, None, ACT_NONE)?;
        self.vlaunch("v_pos_add", &[self.vb("h"), self.wp(&format!("{p}.pos_embed.weight"))?, self.vb("tap_i"), self.vb("tap_w"), Arg::U32(VD), Arg::U32(tt)], (VD * tt).div_ceil(256), 256)?;
        let mut dumps = (vec![], vec![]);
        let read = |e: &Self| -> Result<Vec<f32>> {
            e.list.host_sync()?;
            let mut v = vec![0u16; t * VD as usize];
            e.copy_out(e.vis.as_ref().unwrap().bufs["h"].ptr, &mut v)?;
            Ok(v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
        };
        if dump {
            dumps.0 = read(self)?;
        }
        let scale = 1.0 / (HD as f32).sqrt();
        for b in 0..DEPTH {
            let bp = format!("{p}.blocks.{b}");
            self.vnorm(&format!("{bp}.norm1"), self.vb("h"), VD, self.vb("ln"), VD, VD, tt)?;
            self.vlinear(&format!("{bp}.attn.qkv"), self.vb("ln"), VD, 3 * VD, VD, tt, self.vb("qkv"), 3 * VD, None, ACT_NONE)?;
            self.vlaunch(
                "v_rope_split",
                &[self.vb("qkv"), self.vb("cs"), self.vb("sn"), self.vb("q"), self.vb("k"), self.vb("v"), Arg::U32(NH), Arg::U32(HD), Arg::U32(tt)],
                (tt * NH * HD).div_ceil(256),
                256,
            )?;
            if std::env::var("Q4_VIS_ATTN_SCALAR").is_ok() {
                self.vlaunch("v_attn", &[self.vb("q"), self.vb("k"), self.vb("v"), self.vb("att"), Arg::U32(NH), Arg::U32(HD), Arg::U32(tt), Arg::F32(scale)], NH * tt, 64)?;
            } else {
                // DPAS: one sub-group per (head, 8 queries), 4 sub-groups per work-group
                let sgs = NH * tt.div_ceil(8);
                self.vlaunch("v_attn_dpas", &[self.vb("q"), self.vb("k"), self.vb("v"), self.vb("att"), Arg::U32(NH), Arg::U32(tt), Arg::F32(scale)], sgs.div_ceil(4), 64)?;
            }
            self.vlinear(&format!("{bp}.attn.proj"), self.vb("att"), VD, VD, VD, tt, self.vb("h"), VD, Some(self.vb("h")), ACT_NONE)?;
            self.vnorm(&format!("{bp}.norm2"), self.vb("h"), VD, self.vb("ln"), VD, VD, tt)?;
            self.vlinear(&format!("{bp}.mlp.linear_fc1"), self.vb("ln"), VD, FF, VD, tt, self.vb("mid"), FFP, None, ACT_GELU_TANH)?;
            self.vlinear(&format!("{bp}.mlp.linear_fc2"), self.vb("mid"), FFP, VD, FFP, tt, self.vb("h"), VD, Some(self.vb("h")), ACT_NONE)?;
            if dump && b == 0 {
                dumps.1 = read(self)?;
            }
        }
        // merger: LayerNorm per patch, 4 consecutive patches (one 2 x 2 block) as one 4608 row
        let tm = tt / 4;
        let od = self.vis.as_ref().unwrap().out_dim;
        self.vnorm(&format!("{p}.merger.norm"), self.vb("h"), VD, self.vb("ln"), VD, VD, tt)?;
        self.vlinear(&format!("{p}.merger.linear_fc1"), self.vb("ln"), MRG, MRG, MRG, tm, self.vb("m1"), MRG, None, ACT_GELU_ERF)?;
        self.vlinear(&format!("{p}.merger.linear_fc2"), self.vb("m1"), MRG, od, MRG, tm, self.vb("emb"), od, None, ACT_NONE)?;
        self.list.host_sync()?;
        Ok(dump.then_some(dumps))
    }

    /// The last encoded image's token embeddings (n_tokens x hidden, bf16).
    pub fn vision_embeddings(&self, n_tokens: usize) -> &[u16] {
        let v = self.vis.as_ref().unwrap();
        &v.bufs["emb"].as_slice::<u16>()[..n_tokens * v.out_dim as usize]
    }

    /// Prefill of a prompt with images (P7): `media` = (index of the image's first <|image_pad|> in `ids`, the
    /// preprocessed image), in prompt order. Sets the prompt's M-RoPE table (transformers get_rope_index: text
    /// positions advance by 1, an image's tokens take (t0 + t, t0 + row, t0 + col) and the text after it continues
    /// at t0 + max(rows, cols)), runs the vision tower on the images the prefix cache does not cover, and prefills
    /// (prefill_cached). Without images: the plain path (position = index). Returns (next, draft, reused).
    pub fn prefill_media(&mut self, ids: &[u32], save_at: Option<usize>, media: &[(usize, vision::Image)]) -> Result<(u32, u32, usize)> {
        let mut plan = self.prefill_media_plan(ids, save_at, media)?;
        Ok(self.prefill_run(&mut plan, usize::MAX)?.expect("every chunk run"))
    }

    /// prefill_media's setup (M-RoPE table, media spans, the vision tower for the images past the reused prefix)
    /// and its chunk plan (run with prefill_run; the media embeddings stay valid until the next media prefill).
    pub fn prefill_media_plan(&mut self, ids: &[u32], save_at: Option<usize>, media: &[(usize, vision::Image)]) -> Result<crate::engine::PrefillPlan> {
        if media.is_empty() {
            self.rope_tab.clear();
            self.rope_end = 0;
            self.req_media.clear();
            return self.prefill_plan(ids, save_at);
        }
        let mut tab = Vec::with_capacity(ids.len());
        let mut cur = 0u32;
        let mut spans = vec![];
        let mut row = 0usize;
        let mut it = media.iter().peekable();
        let mut i = 0;
        while i < ids.len() {
            if let Some((start, img)) = it.peek() {
                if *start == i {
                    let (pos, next) = vision::llm_positions(img.grid, cur);
                    anyhow::ensure!(ids[i..].len() >= pos.len(), "image tokens past the prompt");
                    spans.push((i, pos.len(), row, img.hash));
                    row += pos.len();
                    i += pos.len();
                    tab.extend(pos);
                    cur = next;
                    it.next();
                    continue;
                }
            }
            tab.push([cur; 3]);
            cur += 1;
            i += 1;
        }
        anyhow::ensure!(it.next().is_none(), "image starts out of order");
        self.rope_tab = tab;
        self.rope_end = cur;
        if std::env::var("Q4_DBG_NO_MROPE").is_ok() {
            self.rope_tab.clear();
            self.rope_end = 0;
        }
        self.req_media = spans.clone();
        let hidden = self.m.cfg.hidden_size as usize;
        let need = row * hidden * 2;
        if self.media_emb.as_ref().is_none_or(|b| b.size < need) {
            self.media_emb = None;
            let b = self.gpu.alloc(MemKind::Device, need.max(4096 * hidden * 2), 256)?;
            self.media_emb = Some(unsafe { std::mem::transmute::<Buf<'_>, Buf<'g>>(b) });
        }
        // the vision tower for the images past the reused prefix
        let reused = self.cached_prefix(ids);
        for ((start, n, r, _), (_, img)) in spans.iter().zip(media) {
            if start + n <= reused {
                continue;
            }
            self.vision_encode(img, false)?;
            let src = self.vis.as_ref().unwrap().bufs["emb"].ptr;
            let dst = unsafe { (self.media_emb.as_ref().unwrap().ptr as *mut u8).add(r * hidden * 2) } as *mut std::ffi::c_void;
            self.list.copy(dst, src, n * hidden * 2, None, &[])?;
        }
        self.list.host_sync()?;
        self.prefill_plan(ids, save_at)
    }

    fn copy_out(&self, src: *const std::ffi::c_void, dst: &mut [u16]) -> Result<()> {
        let tmp = self.gpu.alloc(MemKind::Shared, dst.len() * 2, 256)?;
        self.list.copy(tmp.ptr, src, dst.len() * 2, None, &[])?;
        self.list.host_sync()?;
        dst.copy_from_slice(&tmp.as_slice::<u16>()[..dst.len()]);
        Ok(())
    }
}
