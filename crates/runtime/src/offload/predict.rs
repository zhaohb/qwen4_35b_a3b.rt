//! Early routing: layer l + 1's experts predicted from layer l's MoE input on the CPU (the router is a softmax top-k,
//! so the largest logits of x times layer l + 1's router rows), while the GPU still runs layer l.

/// Every layer's router rows (bf16 [ne][h], host-readable).
pub struct Predictor {
    routers: Vec<usize>,
    ne: usize,
    h: usize,
}

impl Predictor {
    pub fn new(routers: Vec<usize>, ne: usize, h: usize) -> Predictor {
        Predictor { routers, ne, h }
    }

    /// Layer `l`'s router rows are known (the MTP layer's only when it is loaded).
    pub fn has(&self, l: usize) -> bool {
        self.routers.get(l).is_some_and(|&p| p != 0)
    }

    /// Layer `l`'s `p` most likely experts for each input row of `xs` (f32 [h] each), most likely first; one pass
    /// over the router rows for all of them.
    pub fn top_rows(&self, l: usize, xs: &[Vec<f32>], p: usize) -> Vec<Vec<usize>> {
        let p = p.min(self.ne);
        if p == 0 || xs.iter().any(|x| x.len() < self.h) {
            return vec![vec![]; xs.len()];
        }
        let w = unsafe { std::slice::from_raw_parts(self.routers[l] as *const u16, self.ne * self.h) };
        let mut lg: Vec<Vec<(f32, usize)>> = vec![Vec::with_capacity(self.ne); xs.len()];
        for (e, row) in w.chunks_exact(self.h).enumerate() {
            let d = dot(row);
            for (t, x) in xs.iter().enumerate() {
                lg[t].push((d(&x[..self.h]), e));
            }
        }
        lg.into_iter()
            .map(|mut v| {
                v.select_nth_unstable_by(p - 1, |a, b| b.0.total_cmp(&a.0));
                v.truncate(p);
                v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                v.into_iter().map(|v| v.1).collect()
            })
            .collect()
    }
}

pub fn bf(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// A bf16 row's dot product with x, in 16 independent lanes (vectorized by the compiler).
fn dot(row: &[u16]) -> impl Fn(&[f32]) -> f32 + '_ {
    move |x: &[f32]| {
        let mut acc = [0f32; 16];
        for (r, xc) in row.chunks_exact(16).zip(x.chunks_exact(16)) {
            for j in 0..16 {
                acc[j] += bf(r[j]) * xc[j];
            }
        }
        acc.iter().sum()
    }
}
