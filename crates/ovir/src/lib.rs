//! OpenVINO IR checkpoints (`OpenVINO/Qwen4-35B-A3B-int4-ov`): every tensor the engine needs, located in the IRs and
//! described by its storage form, so the weight loader can place it without interpreting the graph.
//!
//! Storage forms (checked against the BF16 originals of the GPTQ checkpoint, which keeps everything but the experts
//! in BF16):
//!   Q4A: u4 [N][K/128][128] (low nibble first), f16 scale [N][K/128], u4 zero point [N][K/128]: w = s (q - z);
//!        routed experts stack 256 of them per tensor;
//!   U8A: u8 [N][K], f16 scale [N], u8 zero point [N] (lm_head, GDN / PLE conv1d, the MTP mixer's up matrix);
//!   I8S: i8 [N][K], f16 scale [N] (embedding, PLE n-gram table, vision tower);
//!   F32 / BF16: small tensors, some folded by OpenVINO: norms that are applied as (1 + w) are stored as 1 + w, A_log
//!        as exp(A_log). Named matrices are found by name; anonymous small tensors by the op that consumes them.

pub mod ir;

use anyhow::{Context, Result, bail};
use ir::{Const, Et, Ir};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Q4A,
    U8A,
    I8S,
    F32,
    BF16,
}

/// How a small tensor is stored relative to the checkpoint's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fold {
    None,
    /// stored 1 + w
    Minus1,
    /// stored exp(w)
    Log,
}

/// A byte range of one IR's `.bin`.
#[derive(Debug, Clone, Copy)]
pub struct Src {
    pub ir: usize,
    pub off: u64,
    pub len: u64,
}

#[derive(Debug, Clone)]
pub struct OvTensor {
    pub form: Form,
    /// Rows and columns of one matrix (for small tensors: 1 x elements); `count` matrices back to back (experts).
    pub n: u64,
    pub k: u64,
    pub count: u64,
    pub q: Src,
    pub s: Option<Src>,
    pub z: Option<Src>,
    pub fold: Fold,
    /// The Const it came from (for reports).
    pub from: String,
}

/// One layer's routed experts: gate, up [E][I][H] and down [E][H][I], Q4A.
#[derive(Debug, Clone)]
pub struct OvExperts {
    pub gate: OvTensor,
    pub up: OvTensor,
    pub down: OvTensor,
}

pub struct OvCheckpoint {
    pub dir: PathBuf,
    pub irs: Vec<(String, Ir)>,
    files: Vec<File>,
    /// HF tensor name -> location (everything but the routed experts and the n-gram table).
    pub tensors: BTreeMap<String, OvTensor>,
    /// Routed experts per decoder layer, then the MTP layer's if present.
    pub experts: Vec<OvExperts>,
    /// PLE n-gram table [rows][128] I8S.
    pub ngram: OvTensor,
    /// PLE tables: layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes.
    pub ple_tables: [Vec<i64>; 3],
    pub vision_depth: usize,
}

pub const IR_LANG: &str = "language";
pub const IR_MTP: &str = "mtp";

/// True when `dir` holds an OpenVINO IR checkpoint.
pub fn is_ov(dir: &Path) -> bool {
    dir.join("openvino_language_model.xml").exists()
}

impl OvCheckpoint {
    pub fn open(dir: &Path, m: &model::ModelDesc) -> Result<OvCheckpoint> {
        let mut irs = vec![];
        let mut files = vec![];
        for stem in [IR_LANG, IR_MTP, "text_embeddings", "ngram_embeddings", "vision_embeddings", "vision_embeddings_pos", "vision_embeddings_merger"] {
            let xml = dir.join(format!("openvino_{stem}_model.xml"));
            if !xml.exists() {
                if stem == IR_LANG || stem == "text_embeddings" || stem == "ngram_embeddings" {
                    bail!("{} missing", xml.display());
                }
                continue;
            }
            let ir = Ir::parse(&xml)?;
            files.push(File::open(&ir.bin).with_context(|| format!("open {}", ir.bin.display()))?);
            irs.push((stem.to_string(), ir));
        }
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let has_vision = ["vision_embeddings", "vision_embeddings_pos", "vision_embeddings_merger"].iter().all(|s| irs.iter().any(|i| i.0 == *s));
        let vision_depth = if has_vision { cfg["vision_config"]["depth"].as_u64().unwrap_or(0) as usize } else { 0 };
        let mut ck = OvCheckpoint {
            dir: dir.to_path_buf(),
            irs,
            files,
            tensors: BTreeMap::new(),
            experts: vec![],
            ngram: OvTensor { form: Form::I8S, n: 0, k: 0, count: 1, q: Src { ir: 0, off: 0, len: 0 }, s: None, z: None, fold: Fold::None, from: String::new() },
            ple_tables: [vec![], vec![], vec![]],
            vision_depth,
        };
        let has_mtp = ck.ir(IR_MTP).is_some() && m.cfg.mtp_num_hidden_layers > 0;
        for name in required_names(m, has_mtp, vision_depth) {
            let t = ck.locate(&name).with_context(|| format!("OV checkpoint: {name}"))?;
            ck.tensors.insert(name, t);
        }
        for l in 0..m.layers.len() + has_mtp as usize {
            let (irn, p) = if l < m.layers.len() { (IR_LANG, format!("self.model.language_model.layers.{l}.mlp.experts")) } else { (IR_MTP, "self.layers.0.mlp.experts".to_string()) };
            let e = |n: &str| ck.qconst(irn, &format!("{p}.{n}"));
            let ex = OvExperts { gate: e("ov_gate_proj")?, up: e("ov_up_proj")?, down: e("down_proj")? };
            for t in [&ex.gate, &ex.up, &ex.down] {
                if t.form != Form::Q4A || t.count != m.cfg.num_experts as u64 {
                    bail!("{}: {:?} x {} (expected Q4A x {})", t.from, t.form, t.count, m.cfg.num_experts);
                }
            }
            ck.experts.push(ex);
        }
        ck.ngram = ck.qconst("ngram_embeddings", "self.ngram_embeddings.0._openvino_orig_weight")?;
        ck.ple_tables = ck.ple_tables()?;
        Ok(ck)
    }

    pub fn ir(&self, stem: &str) -> Option<(usize, &Ir)> {
        self.irs.iter().enumerate().find(|(_, i)| i.0 == stem).map(|(k, i)| (k, &i.1))
    }

    pub fn read(&self, s: Src) -> Result<Vec<u8>> {
        let mut v = vec![0u8; s.len as usize];
        loader::read_exact_at(&self.files[s.ir], &mut v, s.off).with_context(|| format!("read {} @ {}", self.irs[s.ir].1.bin.display(), s.off))?;
        Ok(v)
    }

    fn src(&self, ir: usize, c: &Const) -> Src {
        Src { ir, off: c.offset, len: c.size }
    }

    /// A compressed matrix by Const name: Q4A (u4 + scale + zero point), U8A (u8 + scale + zero point) or I8S
    /// (i8 + scale). A stacked expert tensor gives `count` = 256.
    fn qconst(&self, stem: &str, name: &str) -> Result<OvTensor> {
        let (k, ir) = self.ir(stem).with_context(|| format!("no {stem} IR"))?;
        let c = ir.get(name).with_context(|| format!("{stem}: no Const {name}"))?;
        let s = ir.get(&format!("{name}/scale")).with_context(|| format!("{name}: no scale"))?;
        let z = ir.get(&format!("{name}/zero_point"));
        let sh = &c.shape;
        let (form, count, n, kk) = match c.et {
            Et::U4 => {
                let d = sh.len();
                if d < 3 || sh[d - 1] != 128 {
                    bail!("{name}: u4 shape {sh:?} (expected [..][N][K/128][128])");
                }
                (Form::Q4A, if d == 4 { sh[0] } else { 1 }, sh[d - 3], sh[d - 2] * 128)
            }
            Et::U8 | Et::I8 => (if c.et == Et::U8 { Form::U8A } else { Form::I8S }, 1, sh[0], sh[1..].iter().product()),
            e => bail!("{name}: element type {e:?} is not a compressed weight"),
        };
        if (form == Form::I8S) != z.is_none() {
            bail!("{name}: {form:?} with{} zero point", if z.is_some() { "" } else { "out" });
        }
        let groups = if form == Form::Q4A { kk / 128 } else { 1 };
        if s.elems() != count * n * groups || z.is_some_and(|z| z.elems() != count * n * groups) {
            bail!("{name}: scale / zero point shapes {:?} / {:?} for {count} x [{n}][{kk}]", s.shape, z.map(|z| &z.shape));
        }
        Ok(OvTensor { form, n, k: kk, count, q: self.src(k, c), s: Some(self.src(k, s)), z: z.map(|z| self.src(k, z)), fold: Fold::None, from: name.to_string() })
    }

    /// The one float Const (more than 8 elements) consumed by op `op` (or `op_<n>`).
    fn small(&self, stem: &str, op: &str, fold: Fold) -> Result<OvTensor> {
        let (k, ir) = self.ir(stem).with_context(|| format!("no {stem} IR"))?;
        let cs: Vec<&Const> = ir.consts_into(op).into_iter().filter(|c| c.elems() > 8).collect();
        match cs.as_slice() {
            [c] => Ok(Self::plain(k, c, fold)),
            _ => bail!("{stem}: {} float Consts into {op}: {:?}", cs.len(), cs.iter().map(|c| (&c.name, &c.shape)).collect::<Vec<_>>()),
        }
    }

    fn plain(k: usize, c: &Const, fold: Fold) -> OvTensor {
        let form = match c.et {
            Et::BF16 => Form::BF16,
            _ => Form::F32,
        };
        OvTensor { form, n: 1, k: c.elems(), count: 1, q: Src { ir: k, off: c.offset, len: c.size }, s: None, z: None, fold, from: c.name.clone() }
    }

    fn locate(&self, hf: &str) -> Result<OvTensor> {
        if hf == "lm_head.weight" {
            return self.qconst(IR_LANG, "self.lm_head._openvino_orig_weight");
        }
        if hf == "model.language_model.embed_tokens.weight" {
            return self.qconst("text_embeddings", "self._openvino_orig_weight");
        }
        if let Some(v) = hf.strip_prefix("model.visual.") {
            return self.locate_vision(v);
        }
        let (stem, body, l, mp) = if let Some(b) = hf.strip_prefix("model.language_model.") {
            (IR_LANG, b, "self.model.language_model.", "__module.model.language_model.")
        } else if let Some(b) = hf.strip_prefix("mtp.") {
            (IR_MTP, b, "self.", "__module.")
        } else {
            bail!("unknown tensor");
        };
        let (module, leaf) = body.rsplit_once('.').context("no module")?;
        let parent = module.rsplit_once('.').map_or("", |p| p.0);
        if leaf == "A_log" {
            return self.small(stem, &format!("{mp}{module}/aten::neg/Multiply"), Fold::Log);
        }
        if leaf == "dt_bias" {
            return self.small(stem, &format!("{mp}{module}/aten::add/Add"), Fold::None);
        }
        if body.ends_with("indexer.k_layernorm.weight") {
            // folded into the layer's QSAPrepare op (its input 5)
            let layer: u32 = body.split('.').nth(1).context("layer")?.parse()?;
            let (k, ir) = self.ir(stem).context("IR")?;
            let cs: Vec<&Const> = ir.port_consts("QSAPrepare", 5).into_iter().filter(|(lr, _)| *lr == Some(layer)).map(|x| x.1).collect();
            return match cs.as_slice() {
                [c] => Ok(Self::plain(k, c, Fold::Minus1)),
                _ => bail!("{} QSAPrepare inputs for layer {layer}", cs.len()),
            };
        }
        if module.ends_with("linear_attn.norm") {
            return self.small(stem, &format!("{mp}{module}/aten::mul/Multiply"), Fold::None);
        }
        if leaf == "weight" && ["hc_norm", "q_norm", "k_norm", "q_layernorm", "norm_conv", "norm_key", "norm_query", "pre_fc_norm_embedding", "pre_fc_norm_hidden"].iter().any(|s| module.ends_with(s)) {
            return self.small(stem, &format!("{mp}{module}/aten::mul/Multiply"), Fold::Minus1);
        }
        if module.ends_with("conv1d") {
            // the PLE conv under its own module name, the GDN conv under its parent's
            return self
                .qconst(stem, &format!("{mp}{module}/aten::_convolution/Reshape"))
                .or_else(|_| self.qconst(stem, &format!("{mp}{parent}/aten::_convolution/Reshape")));
        }
        self.qconst(stem, &format!("{l}{module}._openvino_orig_weight")).or_else(|_| self.qconst(stem, &format!("{l}{module}.weight")))
    }

    fn locate_vision(&self, v: &str) -> Result<OvTensor> {
        const M: &str = "vision_embeddings_merger";
        match v {
            "patch_embed.proj.weight" => return self.qconst("vision_embeddings", "self.proj.weight"),
            "patch_embed.proj.bias" => return self.small("vision_embeddings", "__module.proj/aten::_convolution/Add", Fold::None),
            "pos_embed.weight" => return self.qconst("vision_embeddings_pos", "self._openvino_orig_weight"),
            _ => {}
        }
        let (module, leaf) = v.rsplit_once('.').context("no module")?;
        if module.ends_with("norm1") || module.ends_with("norm2") || module == "merger.norm" {
            return self.small(M, &format!("__module.{module}/aten::layer_norm/{}", if leaf == "weight" { "Multiply" } else { "Add" }), Fold::None);
        }
        if leaf == "bias" {
            let (k, ir) = self.ir(M).context("IR")?;
            let n = format!("self.{module}._openvino_orig_bias");
            return Ok(Self::plain(k, ir.get(&n).with_context(|| format!("no {n}"))?, Fold::None));
        }
        self.qconst(M, &format!("self.{module}._openvino_orig_weight"))
    }

    /// The PLE hash tables from the n-gram IR's integer constants: the multipliers feed `aten::mul/Multiply[_1|_2]`,
    /// the vocabulary sizes `aten::remainder/FloorMod[_1]`, the offsets `aten::add/Add_2` and `Add_4` (8 heads each).
    fn ple_tables(&self) -> Result<[Vec<i64>; 3]> {
        let (k, ir) = self.ir("ngram_embeddings").context("no n-gram IR")?;
        let p = "__module.hash_functions.0/aten::";
        let one = |op: String| -> Result<Vec<i64>> {
            // exactly this op (not op_<n>): the [1, 1] / [1, 1, 8] tables, not the slicing scalars
            let cs: Vec<&Const> = ir.consts.iter().filter(|c| c.et == Et::I64 && c.shape.len() >= 2 && ir.consumer(c.id).is_some_and(|(t, _)| ir.name(t) == op)).collect();
            let c = match cs.as_slice() {
                [c] => *c,
                _ => bail!("{} i64 Consts into {op}", cs.len()),
            };
            let b = self.read(Src { ir: k, off: c.offset, len: c.size })?;
            Ok(b.chunks(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect())
        };
        let mut mult = vec![];
        for op in ["mul/Multiply", "mul/Multiply_1", "mul/Multiply_2"] {
            mult.extend(one(format!("{p}{op}"))?);
        }
        let mut voc = one(format!("{p}remainder/FloorMod"))?;
        voc.extend(one(format!("{p}remainder/FloorMod_1"))?);
        let mut off = one(format!("{p}add/Add_2"))?;
        off.extend(one(format!("{p}add/Add_4"))?);
        Ok([mult, off, voc])
    }

    /// The first `rows` rows of a single (count 1) tensor, for sampling large matrices.
    pub fn head_rows(t: &OvTensor, rows: u64) -> OvTensor {
        Self::slice_rows(t, 0, rows.min(t.n))
    }

    /// Rows r0 .. r1 of a single (count 1) U8A / I8S matrix, or of a Q4A one at an even r0 (zero points pack two
    /// groups per byte); small tensors are returned whole.
    pub fn slice_rows(t: &OvTensor, r0: u64, r1: u64) -> OvTensor {
        if t.count != 1 || matches!(t.form, Form::F32 | Form::BF16) || (r0 == 0 && r1 >= t.n) {
            return t.clone();
        }
        let mut h = t.clone();
        h.n = r1 - r0;
        let cut = |s: Src, off: u64, len: u64| Src { off: s.off + off, len, ..s };
        match t.form {
            Form::Q4A => {
                let g = t.k / 128;
                assert!((r0 * g) % 2 == 0, "Q4A slice at an odd zero-point nibble");
                h.q = cut(t.q, r0 * t.k / 2, h.n * t.k / 2);
                h.s = t.s.map(|s| cut(s, r0 * g * 2, h.n * g * 2));
                h.z = t.z.map(|z| cut(z, r0 * g / 2, (h.n * g).div_ceil(2)));
            }
            _ => {
                h.q = cut(t.q, r0 * t.k, h.n * t.k);
                h.s = t.s.map(|s| cut(s, r0 * 2, h.n * 2));
                h.z = t.z.map(|z| cut(z, r0, h.n));
            }
        }
        h
    }

    /// The tensor as BF16, row-major [count * n][k]: compressed forms dequantized (w = s (q - z), in f32, rounded to
    /// nearest even), small forms unfolded (1 + w -> w, exp(w) -> w).
    pub fn bf16(&self, t: &OvTensor) -> Result<Vec<u16>> {
        Ok(self.f32(t)?.iter().map(|&x| to_bf16(x)).collect())
    }

    pub fn f32(&self, t: &OvTensor) -> Result<Vec<f32>> {
        let q = self.read(t.q)?;
        let half = |b: &[u8]| b.chunks(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect::<Vec<f32>>();
        let rows = (t.count * t.n) as usize;
        let k = t.k as usize;
        Ok(match t.form {
            Form::Q4A => {
                let s = half(&self.read(t.s.unwrap())?);
                let z = self.read(t.z.unwrap())?;
                let nib = |b: &[u8], i: usize| ((b[i / 2] >> ((i & 1) * 4)) & 15) as f32;
                let g = k / 128;
                (0..rows * k).map(|i| {
                    let (r, c) = (i / k, i % k);
                    let gi = r * g + c / 128;
                    s[gi] * (nib(&q, i) - nib(&z, gi))
                }).collect()
            }
            Form::U8A => {
                let s = half(&self.read(t.s.unwrap())?);
                let z = self.read(t.z.unwrap())?;
                (0..rows * k).map(|i| s[i / k] * (q[i] as f32 - z[i / k] as f32)).collect()
            }
            Form::I8S => {
                let s = half(&self.read(t.s.unwrap())?);
                (0..rows * k).map(|i| s[i / k] * (q[i] as i8) as f32).collect()
            }
            Form::F32 | Form::BF16 => {
                let v: Vec<f32> = if t.form == Form::F32 {
                    q.chunks(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
                } else {
                    q.chunks(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect()
                };
                match t.fold {
                    Fold::None => v,
                    Fold::Minus1 => v.iter().map(|x| x - 1.0).collect(),
                    Fold::Log => v.iter().map(|x| x.ln()).collect(),
                }
            }
        })
    }
}

/// Bytes of one Q4A row block: K/2 bytes of nibbles (low nibble first), K/128 f16 scales, K/128 4-bit zero points
/// (low nibble first), padded to 16 bytes. A matrix is N such blocks back to back, so any row (and any group of
/// matrices concatenated along N) is addressed as `base + row * q4a_row_bytes(K)`.
pub fn q4a_row_bytes(k: u64) -> u64 {
    let g = k / 128;
    (k / 2 + g * 2 + g.div_ceil(2)).div_ceil(16) * 16
}

/// Dequantizes one Q4A row block of K columns into `out` (f32): w = s (q - z) per group of 128.
pub fn q4a_decode_row(block: &[u8], k: usize, out: &mut [f32]) {
    let g = k / 128;
    for j in 0..g {
        let s = f16_to_f32(u16::from_le_bytes([block[k / 2 + 2 * j], block[k / 2 + 2 * j + 1]]));
        let z = ((block[k / 2 + 2 * g + j / 2] >> ((j & 1) * 4)) & 15) as f32;
        for i in j * 128..(j + 1) * 128 {
            out[i] = s * (((block[i / 2] >> ((i & 1) * 4)) & 15) as f32 - z);
        }
    }
}

impl OvCheckpoint {
    /// Writes the Q4A matrix `t` (count 1) as row blocks into `dst` (n * q4a_row_bytes(k) bytes); bytes are copied,
    /// not requantized.
    pub fn write_q4a_rows(&self, t: &OvTensor, dst: &mut [u8]) -> Result<()> {
        if t.form != Form::Q4A || t.count != 1 || t.k % 128 != 0 {
            bail!("{}: {:?} x {} [{}][{}] is not a Q4A matrix", t.from, t.form, t.count, t.n, t.k);
        }
        let (n, k, g) = (t.n as usize, t.k as usize, (t.k / 128) as usize);
        let rb = q4a_row_bytes(t.k) as usize;
        if dst.len() != n * rb {
            bail!("{}: {} bytes for {n} row blocks of {rb}", t.from, dst.len());
        }
        let (q, s, z) = (self.read(t.q)?, self.read(t.s.unwrap())?, self.read(t.z.unwrap())?);
        dst.fill(0);
        for r in 0..n {
            let row = &mut dst[r * rb..(r + 1) * rb];
            row[..k / 2].copy_from_slice(&q[r * k / 2..(r + 1) * k / 2]);
            row[k / 2..k / 2 + 2 * g].copy_from_slice(&s[r * g * 2..(r + 1) * g * 2]);
            for j in 0..g {
                let gi = r * g + j;
                let v = (z[gi / 2] >> ((gi & 1) * 4)) & 15;
                row[k / 2 + 2 * g + j / 2] |= v << ((j & 1) * 4);
            }
        }
        Ok(())
    }

    /// A small tensor as BF16 values the kernels can use as-is. For a folded 1 + w the BF16 w is chosen so that
    /// 1 + w in f32 (as the kernels compute it) equals the stored 1 + w where one of the neighbouring BF16 values does.
    pub fn small_bf16(&self, t: &OvTensor) -> Result<Vec<u16>> {
        let v = self.f32(t)?;
        if t.fold != Fold::Minus1 {
            return Ok(v.iter().map(|&x| to_bf16(x)).collect());
        }
        let stored = { let mut u = t.clone(); u.fold = Fold::None; self.f32(&u)? };
        Ok(v.iter().zip(&stored).map(|(&w, &c)| {
            let b = to_bf16(w);
            [b, b.wrapping_add(1), b.wrapping_sub(1)].into_iter().find(|&x| 1.0f32 + f32::from_bits((x as u32) << 16) == c).unwrap_or(b)
        }).collect())
    }

    /// The U8A lm_head as the engine's int8 head: q - 128 (i8), f32 scale and f32 zero point - 128 per row
    /// (w = s (q - z) unchanged).
    pub fn head_i8(&self, t: &OvTensor) -> Result<(Vec<i8>, Vec<f32>, Vec<f32>)> {
        if t.form != Form::U8A {
            bail!("{}: {:?} is not a U8A matrix", t.from, t.form);
        }
        let q = self.read(t.q)?;
        let s = self.read(t.s.unwrap())?;
        let z = self.read(t.z.unwrap())?;
        Ok((
            q.iter().map(|&x| (x as i16 - 128) as i8).collect(),
            s.chunks(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
            z.iter().map(|&x| x as f32 - 128.0).collect(),
        ))
    }
}

/// The HF names of every non-expert tensor the engine reads (language model, MTP layer, vision tower).
pub fn required_names(m: &model::ModelDesc, mtp: bool, vision_depth: usize) -> Vec<String> {
    let lm = "model.language_model";
    let mut v = vec!["lm_head.weight".to_string(), format!("{lm}.embed_tokens.weight")];
    let hc = |p: &str, v: &mut Vec<String>| {
        for b in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for t in ["block_inject_weight", "hc_norm", "input_mix_weight_down", "input_mix_weight_up"] {
                v.push(format!("{p}.{b}.{t}.weight"));
            }
        }
        for t in ["gate", "shared_expert.down_proj", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"] {
            v.push(format!("{p}.mlp.{t}.weight"));
        }
    };
    let attn = |p: &str, v: &mut Vec<String>| {
        for t in ["indexer.index_qk_proj", "indexer.k_layernorm", "indexer.q_layernorm", "k_norm", "k_proj", "o_proj", "q_norm", "q_proj", "v_proj"] {
            v.push(format!("{p}.self_attn.{t}.weight"));
        }
    };
    let mixer = |p: &str, v: &mut Vec<String>| {
        for t in ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"] {
            v.push(format!("{p}.hyper_connection_mixer.{t}.weight"));
        }
    };
    mixer(lm, &mut v);
    for (l, kind) in m.layers.iter().enumerate() {
        let p = format!("{lm}.layers.{l}");
        hc(&p, &mut v);
        match kind {
            model::LayerKind::Gdn => {
                for t in ["A_log", "dt_bias"] {
                    v.push(format!("{p}.linear_attn.{t}"));
                }
                for t in ["conv1d", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "norm", "out_proj"] {
                    v.push(format!("{p}.linear_attn.{t}.weight"));
                }
            }
            model::LayerKind::Attn => attn(&p, &mut v),
        }
        if l as u32 == m.ple_layer {
            for t in ["conv1d", "key_proj", "norm_conv", "norm_key", "norm_query", "value_proj"] {
                v.push(format!("{p}.ple.{t}.weight"));
            }
        }
    }
    if mtp {
        for t in ["fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
            v.push(format!("mtp.{t}.weight"));
        }
        mixer("mtp", &mut v);
        hc("mtp.layers.0", &mut v);
        attn("mtp.layers.0", &mut v);
    }
    let vis = "model.visual";
    if vision_depth > 0 {
        for t in ["patch_embed.proj.weight", "patch_embed.proj.bias", "pos_embed.weight"] {
            v.push(format!("{vis}.{t}"));
        }
        for b in 0..vision_depth {
            for t in ["attn.proj", "attn.qkv", "mlp.linear_fc1", "mlp.linear_fc2", "norm1", "norm2"] {
                v.push(format!("{vis}.blocks.{b}.{t}.weight"));
                v.push(format!("{vis}.blocks.{b}.{t}.bias"));
            }
        }
        for t in ["linear_fc1", "linear_fc2", "norm"] {
            v.push(format!("{vis}.merger.{t}.weight"));
            v.push(format!("{vis}.merger.{t}.bias"));
        }
    }
    v
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalize
            let mut e2 = 113u32;
            let mut m2 = m;
            while m2 & 1024 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | (e2 << 23) | ((m2 & 1023) << 13)
        }
    } else if e == 31 {
        (s << 31) | (255 << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> bf16, round to nearest even (NaN kept quiet).
pub fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}
