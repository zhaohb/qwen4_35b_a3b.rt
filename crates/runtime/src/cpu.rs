//! CPU side of the CPU+GPU split (plan 4.5): a persistent pool of pinned worker threads and the row kernels.
//!
//! The GPU read path has a bandwidth cap; the CPU reads the same DRAM concurrently, so the CPU computing a slice of a
//! GEMV's rows raises the total read rate. Workers are created once and pinned to their own cores; a step hands
//! them a job through an atomic generation counter (no thread creation per step). Kernels accumulate in fp32 like
//! the GPU (only the summation order differs).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// A job: rows [r0, r1) of a split GEMV, executed in chunks by every worker and the caller.
#[derive(Clone, Copy)]
pub enum Job {
    /// int8 head rows: out_bf16[r] = bf16(scale[r] * dot(q[r], x)); also each chunk's (max, argmax) for r < n_valid.
    HeadI8 { q: *const i8, scale: *const f32, x: *const f32, out: *mut u16, k: usize, n_valid: usize },
    /// BF16 rows: out_bf16[r] = bf16(dot(w[r], x)).
    Bf16 { w: *const u16, x: *const f32, out: *mut u16, k: usize },
    /// BF16 rows into fp32: out[r] = dot(w[r], x) (split-K partial slice 0).
    Bf16F32 { w: *const u16, x: *const f32, out: *mut f32, k: usize },
    /// Routed experts gate_up + SwiGLU, task t -> (expert t / (i - lo), row lo + t % (i - lo)):
    /// hh[e*i + r] = bf16(bf16(silu(bf16(gate))) * bf16(up)). w/s: the layer's [E][2i][k] FP8 rows and E8M0 scales.
    MoeGu { w: *const u8, s: *const u8, ids: [u32; 8], x: *const f32, hh: *mut u16, i: usize, k: usize, lo: usize },
    /// Routed experts down, task t -> (expert t / (h - lo), row lo + t % (h - lo)): y[e*h + r] = bf16(bf16(dot) * wt_e).
    MoeDn { w: *const u8, s: *const u8, ids: [u32; 8], wts: [f32; 8], hh: *const f32, y: *mut u16, h: usize, i: usize, lo: usize },
    /// BF16 rows for m <= 8 activation rows (x rows of k, contiguous): out[t * ldo + r] = bf16(dot(w[r], x_t)).
    Bf16M { w: *const u16, x: *const f32, out: *mut u16, ldo: usize, k: usize, m: usize },
    /// As Bf16M into fp32 (split-K partial slice 0 of every row).
    Bf16F32M { w: *const u16, x: *const f32, out: *mut f32, ldo: usize, k: usize, m: usize },
    /// int8 head rows for m <= 8 activation rows: per row t the best (bf16(scale * dot), row) among rows < n_valid.
    HeadI8M { q: *const i8, scale: *const f32, x: *const f32, k: usize, m: usize, n_valid: usize },
}

/// Most activation rows of a multi-row job.
pub const MAXR: usize = 8;
type Best = [(f32, u32); MAXR];
const NO_BEST: Best = [(f32::NEG_INFINITY, u32::MAX); MAXR];
fn merge(into: &mut Best, b: &Best) {
    for (g, x) in into.iter_mut().zip(b) {
        if x.0 > g.0 || (x.0 == g.0 && x.1 < g.1) {
            *g = *x;
        }
    }
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    generation: AtomicU64,
    next: AtomicUsize,
    done: AtomicUsize,
    job: std::sync::Mutex<Option<(Job, usize, usize, usize)>>, // job, r0, r1, chunk
    best: std::sync::Mutex<Best>,
    quit: std::sync::atomic::AtomicBool,
}

pub struct Pool {
    sh: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    pub threads: usize,
}

pub fn bf16_round(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

pub fn pin_current(core: usize) {
    pin_to(core);
}

fn pin_to(core: usize) {
    #[cfg(unix)]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    // Windows: not pinned yet (CPU Sets on the P / E cores)
    #[cfg(not(unix))]
    let _ = core;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8(q: *const i8, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k {
            let v = _mm_loadu_si128(q.add(i) as *const __m128i);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
            a0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x.add(i)), a0);
            a1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x.add(i + 8)), a1);
            i += 16;
        }
        hsum(_mm256_add_ps(a0, a1))
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k {
            let v = _mm256_loadu_si256(w.add(i) as *const __m256i); // 16 bf16
            let lo = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), 16);
            let hi = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)), 16);
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(lo), _mm256_loadu_ps(x.add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(hi), _mm256_loadu_ps(x.add(i + 8)), a1);
            i += 16;
        }
        hsum(_mm256_add_ps(a0, a1))
    }
}

/// 4 rows of bf16 at once (rows `w`, `w + k`, ...): x is loaded once per 16 columns.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_x4(w: *const u16, x: *const f32, k: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    unsafe {
        let mut lo = [_mm256_setzero_ps(); 4];
        let mut hi = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < k {
            let (x0, x1) = (_mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(x.add(i + 8)));
            for j in 0..4 {
                let v = _mm256_loadu_si256(w.add(j * k + i) as *const __m256i);
                let l = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), 16);
                let h = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)), 16);
                lo[j] = _mm256_fmadd_ps(_mm256_castsi256_ps(l), x0, lo[j]);
                hi[j] = _mm256_fmadd_ps(_mm256_castsi256_ps(h), x1, hi[j]);
            }
            i += 16;
        }
        [0, 1, 2, 3].map(|j| hsum(_mm256_add_ps(lo[j], hi[j])))
    }
}

/// 4 rows of int8 at once.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_x4(q: *const i8, x: *const f32, k: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    unsafe {
        let mut lo = [_mm256_setzero_ps(); 4];
        let mut hi = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < k {
            let (x0, x1) = (_mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(x.add(i + 8)));
            for j in 0..4 {
                let v = _mm_loadu_si128(q.add(j * k + i) as *const __m128i);
                let l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                let h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
                lo[j] = _mm256_fmadd_ps(l, x0, lo[j]);
                hi[j] = _mm256_fmadd_ps(h, x1, hi[j]);
            }
            i += 16;
        }
        [0, 1, 2, 3].map(|j| hsum(_mm256_add_ps(lo[j], hi[j])))
    }
}

/// One FP8 row (k bytes, one E8M0 scale per 32) dotted with x: per 32-block, E4M3 -> fp16 x 2^-8 by shifts
/// (exact, also subnormals), F16C to fp32, FMA; the block sum times the scale x 256 (as the GPU kernels).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_fp8(w: *const u8, s: *const u8, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let m7 = _mm256_set1_epi16(0x7f);
        let m8 = _mm256_set1_epi16(0x80u16 as i16);
        let mut acc = _mm256_setzero_ps();
        let mut b = 0;
        while b < k {
            let mut blk0 = _mm256_setzero_ps();
            let mut blk1 = _mm256_setzero_ps();
            for half in 0..2 {
                let o = b + 16 * half;
                let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(w.add(o) as *const __m128i));
                let hb = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(v, m7), 7), _mm256_slli_epi16(_mm256_and_si256(v, m8), 8));
                let lo = _mm256_cvtph_ps(_mm256_castsi256_si128(hb));
                let hi = _mm256_cvtph_ps(_mm256_extracti128_si256(hb, 1));
                blk0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x.add(o)), blk0);
                blk1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x.add(o + 8)), blk1);
            }
            let sc = f32::from_bits((*s.add(b / 32) as u32 + 8) << 23);
            acc = _mm256_fmadd_ps(_mm256_add_ps(blk0, blk1), _mm256_set1_ps(sc), acc);
            b += 32;
        }
        hsum(acc)
    }
}

fn rbf(f: f32) -> f32 {
    f32::from_bits((bf16_round(f) as u32) << 16)
}

/// One bf16 weight row against m <= 8 activation rows (rows of k): per row the same accumulation as dot_bf16.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_m(w: *const u16, x: *const f32, k: usize, m: usize) -> [f32; MAXR] {
    use std::arch::x86_64::*;
    unsafe {
        let mut lo = [_mm256_setzero_ps(); MAXR];
        let mut hi = [_mm256_setzero_ps(); MAXR];
        let mut i = 0;
        while i < k {
            let v = _mm256_loadu_si256(w.add(i) as *const __m256i);
            let l = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), 16));
            let h = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)), 16));
            for t in 0..m {
                let xr = x.add(t * k + i);
                lo[t] = _mm256_fmadd_ps(l, _mm256_loadu_ps(xr), lo[t]);
                hi[t] = _mm256_fmadd_ps(h, _mm256_loadu_ps(xr.add(8)), hi[t]);
            }
            i += 16;
        }
        let mut r = [0f32; MAXR];
        for t in 0..m {
            r[t] = hsum(_mm256_add_ps(lo[t], hi[t]));
        }
        r
    }
}

/// One int8 head row against m <= 8 activation rows: per row the same accumulation as dot_i8.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_m(q: *const i8, x: *const f32, k: usize, m: usize) -> [f32; MAXR] {
    use std::arch::x86_64::*;
    unsafe {
        let mut lo = [_mm256_setzero_ps(); MAXR];
        let mut hi = [_mm256_setzero_ps(); MAXR];
        let mut i = 0;
        while i < k {
            let v = _mm_loadu_si128(q.add(i) as *const __m128i);
            let l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
            for t in 0..m {
                let xr = x.add(t * k + i);
                lo[t] = _mm256_fmadd_ps(l, _mm256_loadu_ps(xr), lo[t]);
                hi[t] = _mm256_fmadd_ps(h, _mm256_loadu_ps(xr.add(8)), hi[t]);
            }
            i += 16;
        }
        let mut r = [0f32; MAXR];
        for t in 0..m {
            r[t] = hsum(_mm256_add_ps(lo[t], hi[t]));
        }
        r
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// Runs rows [a, b) of `job`; returns the best (value, row) of head rows (ties to the lower row).
fn run_rows(job: Job, a: usize, b: usize) -> Best {
    let mut bm = NO_BEST;
    let mut best = (f32::NEG_INFINITY, u32::MAX);
    match job {
        Job::Bf16M { w, x, out, ldo, k, m } => {
            for r in a..b {
                let d = unsafe { dot_bf16_m(w.add(r * k), x, k, m) };
                for t in 0..m {
                    unsafe { *out.add(t * ldo + r) = bf16_round(d[t]) };
                }
            }
        }
        Job::Bf16F32M { w, x, out, ldo, k, m } => {
            for r in a..b {
                let d = unsafe { dot_bf16_m(w.add(r * k), x, k, m) };
                for t in 0..m {
                    unsafe { *out.add(t * ldo + r) = d[t] };
                }
            }
        }
        Job::HeadI8M { q, scale, x, k, m, n_valid } => {
            for r in a..b.min(n_valid) {
                let d = unsafe { dot_i8_m(q.add(r * k), x, k, m) };
                let sc = unsafe { *scale.add(r) };
                for t in 0..m {
                    let fv = f32::from_bits((bf16_round(d[t] * sc) as u32) << 16);
                    if fv > bm[t].0 {
                        bm[t] = (fv, r as u32);
                    }
                }
            }
        }
        Job::HeadI8 { q, scale, x, out, k, n_valid } => {
            let mut put = |r: usize, d: f32| {
                let o = bf16_round(d * unsafe { *scale.add(r) });
                unsafe { *out.add(r) = o };
                let fv = f32::from_bits((o as u32) << 16);
                if r < n_valid && fv > best.0 {
                    best = (fv, r as u32);
                }
            };
            let mut r = a;
            while r + 4 <= b {
                let d = unsafe { dot_i8_x4(q.add(r * k), x, k) };
                (0..4).for_each(|j| put(r + j, d[j]));
                r += 4;
            }
            for r in r..b {
                put(r, unsafe { dot_i8(q.add(r * k), x, k) });
            }
        }
        Job::Bf16 { w, x, out, k } => {
            let mut r = a;
            while r + 4 <= b {
                let d = unsafe { dot_bf16_x4(w.add(r * k), x, k) };
                (0..4).for_each(|j| unsafe { *out.add(r + j) = bf16_round(d[j]) });
                r += 4;
            }
            for r in r..b {
                unsafe { *out.add(r) = bf16_round(dot_bf16(w.add(r * k), x, k)) };
            }
        }
        Job::MoeGu { w, s, ids, x, hh, i, k, lo } => {
            let n = i - lo;
            for t in a..b {
                let (e, r) = (t / n, lo + t % n);
                let (rg, ru) = (ids[e] as usize * 2 * i + r, ids[e] as usize * 2 * i + i + r);
                let (g, u) = unsafe { (dot_fp8(w.add(rg * k), s.add(rg * (k / 32)), x, k), dot_fp8(w.add(ru * k), s.add(ru * (k / 32)), x, k)) };
                let g = rbf(g);
                unsafe { *hh.add(e * i + r) = bf16_round(rbf(g / (1.0 + (-g).exp())) * rbf(u)) };
            }
        }
        Job::MoeDn { w, s, ids, wts, hh, y, h, i, lo } => {
            let n = h - lo;
            for t in a..b {
                let (e, r) = (t / n, lo + t % n);
                let row = ids[e] as usize * h + r;
                let d = unsafe { dot_fp8(w.add(row * i), s.add(row * (i / 32)), hh.add(e * i), i) };
                unsafe { *y.add(e * h + r) = bf16_round(rbf(d) * wts[e]) };
            }
        }
        Job::Bf16F32 { w, x, out, k } => {
            let mut r = a;
            while r + 4 <= b {
                let d = unsafe { dot_bf16_x4(w.add(r * k), x, k) };
                (0..4).for_each(|j| unsafe { *out.add(r + j) = d[j] });
                r += 4;
            }
            for r in r..b {
                unsafe { *out.add(r) = dot_bf16(w.add(r * k), x, k) };
            }
        }
    }
    if best.1 != u32::MAX {
        bm[0] = best;
    }
    bm
}

fn work(sh: &Shared) -> Best {
    let (job, r0, r1, chunk) = sh.job.lock().unwrap().unwrap();
    let mut best = NO_BEST;
    loop {
        let c = sh.next.fetch_add(1, Ordering::AcqRel);
        let a = r0 + c * chunk;
        if a >= r1 {
            break;
        }
        let b = (a + chunk).min(r1);
        let got = run_rows(job, a, b);
        merge(&mut best, &got);
    }
    best
}

impl Pool {
    /// `threads` workers pinned to cores first_core.. (the caller also works).
    pub fn new(threads: usize, first_core: usize) -> Pool {
        let sh = Arc::new(Shared {
            generation: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            job: std::sync::Mutex::new(None),
            best: std::sync::Mutex::new(NO_BEST),
            quit: std::sync::atomic::AtomicBool::new(false),
        });
        let mut workers = vec![];
        for t in 0..threads {
            let sh = sh.clone();
            workers.push(std::thread::spawn(move || {
                pin_to(first_core + t);
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    while sh.generation.load(Ordering::Acquire) == seen {
                        if sh.quit.load(Ordering::Relaxed) {
                            return;
                        }
                        spins += 1;
                        if spins < 200_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
                    }
                    seen = sh.generation.load(Ordering::Acquire);
                    let b = work(&sh);
                    merge(&mut sh.best.lock().unwrap(), &b);
                    sh.done.fetch_add(1, Ordering::AcqRel);
                }
            }));
        }
        Pool { sh, workers, threads }
    }

    /// Runs rows [r0, r1) of `job` on all workers and the caller; returns the best (value, row) (head jobs).
    pub fn run(&self, job: Job, r0: usize, r1: usize, chunk: usize) -> (f32, u32) {
        self.run_m(job, r0, r1, chunk)[0]
    }

    /// As run, with the best (value, row) per activation row (multi-row head jobs).
    pub fn run_m(&self, job: Job, r0: usize, r1: usize, chunk: usize) -> [(f32, u32); MAXR] {
        *self.sh.job.lock().unwrap() = Some((job, r0, r1, chunk));
        *self.sh.best.lock().unwrap() = NO_BEST;
        self.sh.next.store(0, Ordering::Release);
        self.sh.done.store(0, Ordering::Release);
        self.sh.generation.fetch_add(1, Ordering::AcqRel);
        let mine = work(&self.sh);
        while self.sh.done.load(Ordering::Acquire) < self.threads {
            std::hint::spin_loop();
        }
        let mut g = *self.sh.best.lock().unwrap();
        merge(&mut g, &mine);
        g
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.quit.store(true, Ordering::Relaxed);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
