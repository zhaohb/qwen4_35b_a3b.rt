//! Image preprocessing for the vision tower (P7), host side, as transformers 5.26 Qwen2VLImageProcessor with the
//! checkpoint's preprocessor_config.json (patch 16, temporal patch 2, merge 2, mean = std = 0.5):
//! decode -> RGB8 -> smart_resize to multiples of 32 within [min_pixels, max_pixels] -> antialiased bicubic resize
//! (torchvision's uint8 path = PIL's algorithm: a = -0.5, support scaled by the downscale factor, horizontal pass
//! then vertical, uint8 between and after) -> (x - 127.5) / 127.5 in fp32 -> patches of 3 x 2 x 16 x 16 values in
//! 2 x 2 merge-block order. Also the per-patch tables of the vision tower (bilinear position-embedding taps, axial
//! RoPE) and the LLM's 3D (M-RoPE) positions of the image tokens.
use anyhow::{Context, Result, bail};

pub const PATCH: usize = 16;
pub const TEMPORAL: usize = 2;
pub const MERGE: usize = 2;
pub const PATCH_DIM: usize = 3 * TEMPORAL * PATCH * PATCH;

/// A preprocessed image: grid (t, h, w) in patches, patches in merge-block order (n x PATCH_DIM, fp32).
pub struct Image {
    pub grid: [usize; 3],
    pub patches: Vec<f32>,
    /// FNV-1a hash of the patches (prefix-cache key of the image's tokens).
    pub hash: u64,
}

impl Image {
    pub fn n_patches(&self) -> usize {
        self.grid[0] * self.grid[1] * self.grid[2]
    }
    /// LLM tokens of the image (<|image_pad|> count).
    pub fn n_tokens(&self) -> usize {
        self.n_patches() / (MERGE * MERGE)
    }
}

/// transformers' smart_resize (factor 32).
pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    let (hf, wf) = (h as f64, w as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 {
        bail!("absolute aspect ratio must be smaller than 200");
    }
    let f = factor as f64;
    // Python round(): half to even
    let rnd = |x: f64| -> f64 {
        let r = x.round();
        if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
    };
    let (mut hb, mut wb) = (rnd(hf / f) * f, rnd(wf / f) * f);
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// PIL-style coefficients for resampling `inp` samples to `out`: (first tap, normalised weights) per output.
fn coeffs(inp: usize, out: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = inp as f64 / out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    (0..out)
        .map(|x| {
            let center = (x as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor() as i64).max(0) as usize;
            let xmax = (((center + support + 0.5).floor() as i64).min(inp as i64) as usize).max(xmin);
            let mut w: Vec<f64> = (xmin..xmax).map(|i| bicubic((i as f64 - center + 0.5) / filterscale)).collect();
            let s: f64 = w.iter().sum();
            if s != 0.0 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (xmin, w)
        })
        .collect()
}

fn clip8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Antialiased bicubic resize of an RGB8 image (h x w x 3) to (oh, ow): horizontal pass, then vertical.
pub fn resize(src: &[u8], h: usize, w: usize, oh: usize, ow: usize) -> Vec<u8> {
    let mut img = src.to_vec();
    let mut cw = w;
    if ow != w {
        let cx = coeffs(w, ow);
        let mut dst = vec![0u8; h * ow * 3];
        for y in 0..h {
            for (x, (x0, ws)) in cx.iter().enumerate() {
                for c in 0..3 {
                    let s: f64 = ws.iter().enumerate().map(|(k, &wt)| wt * img[(y * w + x0 + k) * 3 + c] as f64).sum();
                    dst[(y * ow + x) * 3 + c] = clip8(s);
                }
            }
        }
        img = dst;
        cw = ow;
    }
    if oh != h {
        let cy = coeffs(h, oh);
        let mut dst = vec![0u8; oh * cw * 3];
        for (y, (y0, ws)) in cy.iter().enumerate() {
            for x in 0..cw {
                for c in 0..3 {
                    let s: f64 = ws.iter().enumerate().map(|(k, &wt)| wt * img[((y0 + k) * cw + x) * 3 + c] as f64).sum();
                    dst[(y * cw + x) * 3 + c] = clip8(s);
                }
            }
        }
        img = dst;
    }
    img
}

/// Decodes and preprocesses an encoded image (PNG / JPEG / ...).
pub fn preprocess(bytes: &[u8], min_pixels: usize, max_pixels: usize) -> Result<Image> {
    let img = image::load_from_memory(bytes).context("decode image")?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (oh, ow) = smart_resize(h, w, PATCH * MERGE, min_pixels, max_pixels)?;
    let px = if (oh, ow) == (h, w) { img.into_raw() } else { resize(img.as_raw(), h, w, oh, ow) };
    let (gh, gw) = (oh / PATCH, ow / PATCH);
    let n = gh * gw;
    let mut patches = vec![0f32; n * PATCH_DIM];
    // patch order: block row, block col, row in block, col in block; values: channel, temporal copy, y, x
    let mut i = 0;
    for bh in 0..gh / MERGE {
        for bw in 0..gw / MERGE {
            for mh in 0..MERGE {
                for mw in 0..MERGE {
                    let (pr, pc) = (bh * MERGE + mh, bw * MERGE + mw);
                    let out = &mut patches[i * PATCH_DIM..(i + 1) * PATCH_DIM];
                    for c in 0..3 {
                        for t in 0..TEMPORAL {
                            for y in 0..PATCH {
                                for x in 0..PATCH {
                                    let v = px[((pr * PATCH + y) * ow + pc * PATCH + x) * 3 + c] as f32;
                                    out[((c * TEMPORAL + t) * PATCH + y) * PATCH + x] = (v - 127.5) / 127.5;
                                }
                            }
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    let mut hash = 0xcbf29ce484222325u64;
    for v in &patches {
        for b in v.to_bits().to_le_bytes() {
            hash = (hash ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    Ok(Image { grid: [1, gh, gw], patches, hash })
}

/// (row, col) of every patch in merge-block order.
fn patch_rc(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(gh * gw);
    for bh in 0..gh / MERGE {
        for bw in 0..gw / MERGE {
            for mh in 0..MERGE {
                for mw in 0..MERGE {
                    v.push((bh * MERGE + mh, bw * MERGE + mw));
                }
            }
        }
    }
    v
}

/// Bilinear (align_corners) taps of the side x side learned position table for every patch: (indices, weights).
pub fn pos_taps(gh: usize, gw: usize, side: usize) -> (Vec<[u32; 4]>, Vec<[f32; 4]>) {
    let axis = |i: usize, size: usize| -> ([usize; 2], [f32; 2]) {
        let src = i as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
        let fl = src.floor();
        let t0 = (fl as usize).min(side - 1);
        let t1 = (fl as usize + 1).min(side - 1);
        let d0 = (src - fl).abs();
        let d1 = (src - fl - 1.0).abs();
        ([t0, t1], [(1.0 - d0).max(0.0), (1.0 - d1).max(0.0)])
    };
    let (mut idx, mut wts) = (vec![], vec![]);
    for (r, c) in patch_rc(gh, gw) {
        let (ht, hw) = axis(r, gh);
        let (wt, ww) = axis(c, gw);
        idx.push([(ht[0] * side + wt[0]) as u32, (ht[0] * side + wt[1]) as u32, (ht[1] * side + wt[0]) as u32, (ht[1] * side + wt[1]) as u32]);
        wts.push([hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]]);
    }
    (idx, wts)
}

/// Axial RoPE of the vision tower per patch: (cos, sin), each n x head_dim (h frequencies then w, repeated twice).
pub fn vit_rope(gh: usize, gw: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let sd = head_dim / 2; // spatial dim per axis pair
    let inv: Vec<f32> = (0..sd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / sd as f32)).collect();
    let (mut cos, mut sin) = (vec![], vec![]);
    for (r, c) in patch_rc(gh, gw) {
        let f: Vec<f32> = inv.iter().map(|&v| r as f32 * v).chain(inv.iter().map(|&v| c as f32 * v)).collect();
        for _ in 0..2 {
            cos.extend(f.iter().map(|x| x.cos()));
            sin.extend(f.iter().map(|x| x.sin()));
        }
    }
    (cos, sin)
}

/// The LLM's (t, h, w) positions of an image's tokens starting at text position `start`, and the next text
/// position (start + max(h, w) in merged units), as transformers' get_rope_index.
pub fn llm_positions(grid: [usize; 3], start: u32) -> (Vec<[u32; 3]>, u32) {
    let (gt, gh, gw) = (grid[0], grid[1] / MERGE, grid[2] / MERGE);
    let mut v = Vec::with_capacity(gt * gh * gw);
    for t in 0..gt {
        for y in 0..gh {
            for x in 0..gw {
                v.push([start + t as u32, start + y as u32, start + x as u32]);
            }
        }
    }
    (v, start + gh.max(gw) as u32)
}
