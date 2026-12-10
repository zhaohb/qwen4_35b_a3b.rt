//! All text-model weights in one host-USM arena, read straight from the shards with pread.
//!
//! Host USM instead of device USM: P0 measured the GPU reading both at the same bandwidth on real weights,
//! host USM needs no staging copy, and the CPU can read the same bytes for the CPU+GPU split (plan 4.5).
//! Layout:
//!   dense tensors (BF16 and the I64 PLE tables): one span each, as in the checkpoint ([N][K] row-major);
//!   routed experts per layer: gate_up [256][1024][2048] E4M3 (gate rows then up rows, as transformers'
//!     fused gate_up_proj), its E8M0 scales [256][1024][64], down [256][2048][512], scales [256][2048][16];
//!   PLE n-gram table: the 128 shards back to back [160003584][128] E4M3 and scales [160003584][4].
//! GPTQ int4 checkpoints (Qwen4-35B-A3B-GPTQ-Int4: routed experts only, group 128, symmetric, zero 8): every
//!   expert row's nibbles back to back (the transposed [K/8][N] int32 qweight: row n = column n, 8 k per word, low
//!   nibble first) and fp16 scales per (row, group) (the transposed [K/G][N] scales); w = s (q - 8).
//!   BF16 experts (that checkpoint's MTP layer): gate_up [256][1024][2048], down [256][2048][512] BF16.
//!   BF16 PLE table: [rows][128] BF16, no scales.
//! Spans are 256-byte aligned. Shards are read in file order and their page cache dropped afterwards.

use anyhow::{Context, Result, bail};
use loader::{Checkpoint, TensorInfo};
use model::ModelDesc;
use std::collections::HashMap;
use std::time::Instant;
use ze::{Buf, Gpu, MemKind};

const ALIGN: u64 = 256;

#[path = "weights_ov.rs"]
mod ov;

#[derive(Debug, Clone, Copy)]
pub struct Span {
    pub offset: u64,
    pub bytes: u64,
}

/// Storage format of a layer's routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFmt {
    /// E4M3 + E8M0 scale per 32 (compressed-tensors mxfp8).
    Mxfp8,
    /// GPTQ int4, symmetric (zero 8), fp16 scale per `group` along K.
    Gptq4 { group: u32 },
    /// BF16 (no scales).
    Bf16,
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertLayer {
    pub fmt: ExpertFmt,
    pub gate_up: Span,
    pub gate_up_scale: Span,
    pub down: Span,
    pub down_scale: Span,
}

pub struct Weights<'g> {
    pub arena: Buf<'g>,
    pub dense: HashMap<String, Span>,
    /// Row-concatenated groups: `<layer>.gdn_in`, `.attn_in`, `.moe_in`, `.<hc block>.down_inject`.
    pub groups: HashMap<String, Span>,
    pub experts: Vec<ExpertLayer>,
    pub ngram: Span,
    pub ngram_scale: Span,
    pub ngram_rows: u64,
    /// The PLE n-gram table is BF16 (no scales), else E4M3 + E8M0.
    pub ngram_bf16: bool,
    /// The PLE n-gram table left in the checkpoint files, mapped read-only (default; Q4_PLE_MMAP=0 loads it into
    /// the arena): the rows a step uses are copied by the CPU into a small staging buffer.
    pub ple_map: Option<PleMap>,
    /// Q4_OFFLOAD=1: the int4 routed experts are in the expert file, not in the arena.
    pub offload: Option<crate::offload::OffloadSrc>,
    /// Tensors kept in process memory instead of the GPU-visible arena (with the offload: the token embedding, of
    /// which a step needs a few rows, and the BF16 lm_head, read once to build the int8 head).
    pub cpu: HashMap<String, Vec<u8>>,
    /// Dense tensors and row groups stored as Q4A row blocks (OpenVINO int4 checkpoints, [`ovir::q4a_row_bytes`]);
    /// everything else is BF16. Empty for safetensors checkpoints.
    pub q4a: std::collections::HashSet<String>,
    /// The PLE n-gram rows are int8 with one f16 scale per row (OpenVINO).
    pub ngram_i8: bool,
    /// OpenVINO: the int8 lm_head as stored: q - 128, f32 scale and f32 zero point - 128 per row.
    pub head_ov: Option<(Vec<i8>, Vec<f32>, Vec<f32>)>,
    /// OpenVINO: every layer's router rows [ne][h] as BF16, for the offload's expert prediction on the CPU.
    pub routers_bf16: Vec<Vec<u16>>,
}

/// The tensors [`Weights::cpu`] holds with the MoE offload.
pub const CPU_SIDE: [&str; 2] = ["model.language_model.embed_tokens.weight", "lm_head.weight"];

/// The PLE n-gram table mapped from the checkpoint files (21 GB FP8 / 41 GB BF16 that a step reads 16 rows of
/// per token): row r is row r % rows_per of shard r / rows_per; FP8 rows have their E8M0 scales beside.
pub struct PleMap {
    pub rows_per: u64,
    /// Bytes of a row (width x 1 or 2) and of its scales (width / 32, 0 for BF16).
    pub row_bytes: usize,
    pub scale_bytes: usize,
    #[cfg_attr(not(unix), allow(dead_code))]
    data: Vec<*const u8>,
    #[cfg_attr(not(unix), allow(dead_code))]
    scale: Vec<*const u8>,
    maps: Vec<(*mut std::ffi::c_void, usize)>,
    /// The table's (file, offset, bytes) ranges, for the page-cache prefetch.
    ranges: Vec<(std::path::PathBuf, u64, u64)>,
    /// Windows (no mapping): per part the (file, offset) of its rows and scales, read unbuffered.
    #[cfg(not(unix))]
    rd: Vec<(usize, u64, u64)>,
    /// Per file, one handle per reader thread (reads on one synchronous handle are serialized).
    #[cfg(not(unix))]
    files: Vec<Vec<std::fs::File>>,
    /// Reader threads for the few rows of a decode step / small chunk (started on first use).
    #[cfg(not(unix))]
    pool: std::sync::OnceLock<PlePool>,
}

/// PLE_READERS persistent threads, reader i on handle i: [`PleMap::copy_rows`] hands each a read (row or scale) and
/// waits for all.
#[cfg(not(unix))]
struct PlePool {
    slots: Vec<std::sync::Arc<PleSlot>>,
    left: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// An event (`*const ze::Event`) the reader finishing a batch last signals (0: none).
    done_ev: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// One reader's reads: (file, offset, destination, bytes) each, or None.
#[cfg(not(unix))]
struct PleSlot {
    job: std::sync::Mutex<Option<Vec<(usize, u64, usize, usize)>>>,
    cv: std::sync::Condvar,
}

#[cfg(not(unix))]
impl PlePool {
    fn start(map: *const PleMap) -> PlePool {
        let left = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let done_ev = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let map = map as usize;
        let slots = (0..PLE_READERS)
            .map(|rd| {
                let slot = std::sync::Arc::new(PleSlot { job: std::sync::Mutex::new(None), cv: std::sync::Condvar::new() });
                let (s, left, done_ev) = (slot.clone(), left.clone(), done_ev.clone());
                std::thread::Builder::new()
                    .name(format!("ple-reader-{rd}"))
                    .spawn(move || loop {
                        let job = {
                            let mut g = s.job.lock().unwrap();
                            loop {
                                if let Some(j) = g.take() {
                                    break j;
                                }
                                g = s.cv.wait(g).unwrap();
                            }
                        };
                        // the map outlives the reads: copy_rows waits for every job it handed out
                        let m = unsafe { &*(map as *const PleMap) };
                        for &(f, off, d, n) in &job {
                            m.read_unbuffered(f, rd, off, d as *mut u8, n);
                        }
                        if left.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                            let ev = done_ev.swap(0, std::sync::atomic::Ordering::AcqRel);
                            if ev != 0 {
                                // the engine keeps the event alive until the step's fence
                                let _ = unsafe { &*(ev as *const ze::Event<'_>) }.host_signal();
                            }
                        }
                    })
                    .expect("PLE reader thread");
                slot
            })
            .collect();
        PlePool { slots, left, done_ev }
    }
}

/// Reader threads of [`PleMap::copy_rows`] on Windows (unbuffered 4-8 KiB reads want a deep queue).
#[cfg(not(unix))]
const PLE_READERS: usize = 32;

unsafe impl Send for PleMap {}
unsafe impl Sync for PleMap {}

impl PleMap {
    /// Copies table row `r` (and its scales) to `dst` (and `dst_scale`).
    pub fn copy_row(&self, r: u64, dst: *mut u8, dst_scale: *mut u8) {
        let (s, l) = ((r / self.rows_per) as usize, (r % self.rows_per) as usize);
        #[cfg(not(unix))]
        {
            let (f, d, sc) = self.rd[s];
            self.read_unbuffered(f, 0, d + (l * self.row_bytes) as u64, dst, self.row_bytes);
            if self.scale_bytes > 0 {
                self.read_unbuffered(f, 0, sc + (l * self.scale_bytes) as u64, dst_scale, self.scale_bytes);
            }
            return;
        }
        #[cfg(unix)]
        unsafe {
            std::ptr::copy_nonoverlapping(self.data[s].add(l * self.row_bytes), dst, self.row_bytes);
            if self.scale_bytes > 0 {
                std::ptr::copy_nonoverlapping(self.scale[s].add(l * self.scale_bytes), dst_scale, self.scale_bytes);
            }
        }
    }
}

/// Reads into `buf` at `off` until at least `need` bytes are in (unbuffered: whole sectors, maybe short at the end of
/// the file).
#[cfg(not(unix))]
fn read_at_least(f: &std::fs::File, buf: &mut [u8], off: u64, need: usize) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < need {
        let n = f.seek_read(&mut buf[done..], off + done as u64)?;
        if n == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        }
        done += n;
    }
    Ok(())
}

#[cfg(not(unix))]
impl PleMap {
    /// `n` bytes at `off` of file `f` into `dst` through a sector-aligned window (unbuffered: no page cache), on
    /// the handle of reader `rd`.
    fn read_unbuffered(&self, f: usize, rd: usize, off: u64, dst: *mut u8, n: usize) {
        #[repr(C, align(4096))]
        struct Win([u8; 8192]);
        thread_local!(static WIN: std::cell::RefCell<Box<Win>> = std::cell::RefCell::new(Box::new(Win([0; 8192]))));
        let a = off & !4095;
        let len = ((off + n as u64).div_ceil(4096) * 4096 - a) as usize;
        WIN.with(|w| {
            let mut w = w.borrow_mut();
            let buf = &mut w.0[..len];
            // a window past the end of the file (a table at the end of it): the read stops at the end, which is
            // fine once the row is in
            if let Err(e) = read_at_least(&self.files[f][rd], buf, a, (off + n as u64 - a) as usize) {
                // the row cannot be fetched: fail loudly rather than run on stale rows
                panic!("PLE row read at {off}: {e}");
            }
            unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr().add((off - a) as usize), dst, n) };
        });
    }
}

impl PleMap {
    /// Copies the rows of `jobs` (row, destination, scale destination); on Windows on PLE_READERS threads for a
    /// chunk's rows (16 per token).
    pub fn copy_rows(&self, jobs: &[(u64, usize, usize)]) {
        self.copy_rows_ev(jobs, None)
    }

    /// copy_rows; with `done` the call returns once the reads are handed out (Windows pool) and `done` is signalled
    /// when the last one finished (elsewhere: after the copies).
    pub fn copy_rows_ev(&self, jobs: &[(u64, usize, usize)], done: Option<&ze::Event<'_>>) {
        #[cfg(not(unix))]
        if std::env::var("Q4_PLE_POOL").map_or(true, |v| v != "0") && !jobs.is_empty() {
            // the reads (rows and scales) dealt round-robin to the pool's readers, all readers in flight together
            let pool = self.pool.get_or_init(|| PlePool::start(self as *const PleMap));
            let mut reads = vec![];
            for &(r, d, s) in jobs {
                let (p, l) = ((r / self.rows_per) as usize, (r % self.rows_per) as usize);
                let (f, off, soff) = self.rd[p];
                reads.push((f, off + (l * self.row_bytes) as u64, d, self.row_bytes));
                if self.scale_bytes > 0 {
                    reads.push((f, soff + (l * self.scale_bytes) as u64, s, self.scale_bytes));
                }
            }
            let nr = reads.len().min(PLE_READERS);
            let mut per: Vec<Vec<(usize, u64, usize, usize)>> = vec![vec![]; nr];
            for (i, r) in reads.into_iter().enumerate() {
                per[i % nr].push(r);
            }
            // (a previous batch is complete: callers wait for it, or for its event before the next step)
            while pool.left.load(std::sync::atomic::Ordering::Acquire) > 0 {
                std::hint::spin_loop();
            }
            pool.done_ev.store(done.map_or(0, |e| e as *const ze::Event<'_> as usize), std::sync::atomic::Ordering::Release);
            pool.left.store(nr, std::sync::atomic::Ordering::Release);
            for (slot, job) in pool.slots.iter().zip(per) {
                *slot.job.lock().unwrap() = Some(job);
                slot.cv.notify_one();
            }
            if done.is_none() {
                while pool.left.load(std::sync::atomic::Ordering::Acquire) > 0 {
                    std::hint::spin_loop();
                }
            }
            return;
        }
        self.copy_rows_sync(jobs);
        if let Some(e) = done {
            let _ = e.host_signal();
        }
    }

    fn copy_rows_sync(&self, jobs: &[(u64, usize, usize)]) {
        #[cfg(not(unix))]
        if jobs.len() >= 64 {
            let per = jobs.len().div_ceil(PLE_READERS);
            std::thread::scope(|sc| {
                for (rd, part) in jobs.chunks(per).enumerate() {
                    sc.spawn(move || {
                        for &(r, d, s) in part {
                            let (p, l) = ((r / self.rows_per) as usize, (r % self.rows_per) as usize);
                            let (f, off, soff) = self.rd[p];
                            self.read_unbuffered(f, rd, off + (l * self.row_bytes) as u64, d as *mut u8, self.row_bytes);
                            if self.scale_bytes > 0 {
                                self.read_unbuffered(f, rd, soff + (l * self.scale_bytes) as u64, s as *mut u8, self.scale_bytes);
                            }
                        }
                    });
                }
            });
            return;
        }
        for &(r, d, s) in jobs {
            self.copy_row(r, d as *mut u8, s as *mut u8);
        }
    }

    /// Reads the table into the page cache on a background thread (pread in 8 MB steps; posix_fadvise WILLNEED
    /// returned at once and cached nothing on the test machine): the pages are not locked or mapped, so the kernel can still
    /// reclaim them, but requests after a start do not wait on the disk for their rows (cold: int4 decode 45.8 vs
    /// 40.3 ms warm; the table is cached some seconds after load).
    pub fn prefetch(&self) {
        let ranges = self.ranges.clone();
        std::thread::spawn(move || {
            let mut buf = vec![0u8; 8 << 20];
            let t0 = std::time::Instant::now();
            let mut total = 0u64;
            for (path, off, len) in ranges {
                let Ok(f) = std::fs::File::open(&path) else { continue };
                let mut o = off;
                while o < off + len {
                    let n = (buf.len() as u64).min(off + len - o) as usize;
                    if loader::read_exact_at(&f, &mut buf[..n], o).is_err() {
                        break;
                    }
                    o += n as u64;
                }
                total += o - off;
            }
            eprintln!("PLE table in page cache: {:.1} GB in {:.1} s", total as f64 / 1e9, t0.elapsed().as_secs_f64());
        });
    }
}

impl Drop for PleMap {
    fn drop(&mut self) {
        for &(p, n) in &self.maps {
            #[cfg(unix)]
            unsafe { libc::munmap(p, n) };
            #[cfg(not(unix))]
            let _ = (p, n);
        }
    }
}

/// Maps checkpoint shard files read-only (random access: no read-ahead), once each.
#[cfg(unix)]
fn map_shard(ck: &Checkpoint, shard: usize, maps: &mut Vec<(usize, *mut std::ffi::c_void, usize)>) -> Result<*const u8> {
    if let Some(m) = maps.iter().find(|m| m.0 == shard) {
        return Ok(m.1 as *const u8);
    }
    use std::os::unix::io::AsRawFd;
    let f = std::fs::File::open(&ck.shards[shard])?;
    let len = f.metadata()?.len() as usize;
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
    anyhow::ensure!(p != libc::MAP_FAILED, "mmap {}", ck.shards[shard].display());
    unsafe { libc::madvise(p, len, libc::MADV_RANDOM) };
    maps.push((shard, p, len));
    Ok(p as *const u8)
}

/// Windows: no mapping (it would fill the shared memory with page cache); PleMap reads the rows unbuffered
///, so the base is null and only the tensor offsets matter.
#[cfg(not(unix))]
fn map_shard(_ck: &Checkpoint, _shard: usize, _maps: &mut Vec<(usize, *mut std::ffi::c_void, usize)>) -> Result<*const u8> {
    Ok(std::ptr::null())
}

/// int8 lm_head: per-row symmetric int8 (round half to even, clamp to [-127, 127]) with an fp32 scale =
/// max|w| / 127 per row, quantised on the CPU at load (user-approved; arc-server's serving default).
pub struct HeadI8<'g> {
    pub q: Buf<'g>,
    pub scale: Buf<'g>,
    pub rows: usize,
    pub k: usize,
    /// A zero point per row (OpenVINO's u8 head: w = scale (q - zp)); None: symmetric.
    pub zp: Option<Buf<'g>>,
}

impl<'g> HeadI8<'g> {
    pub fn quantize(gpu: &'g Gpu, w: &Weights<'_>, name: &str, rows: usize, k: usize) -> Result<HeadI8<'g>> {
        let src = match w.cpu.get(name) {
            Some(v) => v.as_slice(),
            None => w.bytes(w.dense.get(name).with_context(|| name.to_string())?),
        };
        anyhow::ensure!(src.len() == rows * k * 2, "{name}: {} bytes for [{rows}][{k}] bf16", src.len());
        let mut q = gpu.alloc(MemKind::Host, rows * k, 1 << 21)?;
        let mut scale = gpu.alloc(MemKind::Host, rows * 4, 4096)?;
        let qs = q.as_slice_mut::<i8>();
        let ss = scale.as_slice_mut::<f32>();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let chunk = rows.div_ceil(threads);
        std::thread::scope(|sc| {
            for ((qc, sc_), r0) in qs.chunks_mut(chunk * k).zip(ss.chunks_mut(chunk)).zip((0..rows).step_by(chunk)) {
                sc.spawn(move || {
                    for (i, srow) in sc_.iter_mut().enumerate() {
                        let r = r0 + i;
                        let row = &src[r * k * 2..(r + 1) * k * 2];
                        let vals: Vec<f32> = row.chunks(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect();
                        let amax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                        *srow = sc;
                        for (j, v) in vals.iter().enumerate() {
                            qc[i * k + j] = (v / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                        }
                    }
                });
            }
        });
        Ok(HeadI8 { q, scale, rows, k, zp: None })
    }

    /// The head as stored in an OpenVINO checkpoint: q (int8), a scale and a zero point per row.
    pub fn from_parts(gpu: &'g Gpu, parts: &(Vec<i8>, Vec<f32>, Vec<f32>), rows: usize, k: usize) -> Result<HeadI8<'g>> {
        let (qv, sv, zv) = parts;
        anyhow::ensure!(qv.len() == rows * k && sv.len() == rows && zv.len() == rows, "int8 head: {} / {} / {} values for [{rows}][{k}]", qv.len(), sv.len(), zv.len());
        let mut q = gpu.alloc(MemKind::Host, rows * k, 1 << 21)?;
        let mut scale = gpu.alloc(MemKind::Host, rows * 4, 4096)?;
        let mut zp = gpu.alloc(MemKind::Host, rows * 4, 4096)?;
        q.as_slice_mut::<i8>().copy_from_slice(qv);
        scale.as_slice_mut::<f32>().copy_from_slice(sv);
        zp.as_slice_mut::<f32>().copy_from_slice(zv);
        Ok(HeadI8 { q, scale, rows, k, zp: Some(zp) })
    }
}

/// Waits (up to 120 s) until MemAvailable covers `bytes` plus 4 GB: a previous engine's GPU memory is reclaimed
/// by the driver for a while after its process exits, and allocating ~65 GB meanwhile ended in device-lost errors
/// and stalls (2026-12-06). Fails with a clear error if the memory never frees.
fn wait_for_memory(bytes: u64) -> Result<()> {
    let need = bytes + (4u64 << 30);
    let avail = || -> u64 {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()))
            .map_or(u64::MAX, |kb| kb * 1024)
    };
    for i in 0..120 {
        let a = avail();
        if a >= need {
            return Ok(());
        }
        if i == 0 {
            eprintln!("waiting for memory: {:.1} GB available, {:.1} GB needed", a as f64 / 1e9, need as f64 / 1e9);
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
    bail!("not enough memory for the weights: {:.1} GB available, {:.1} GB needed", avail() as f64 / 1e9, need as f64 / 1e9)
}

pub struct LoadStats {
    pub bytes: u64,
    pub seconds: f64,
}

/// A copy's transform: none, or a transpose of a [rows][cols] matrix of 4- / 2-byte elements.
#[derive(Clone, Copy, PartialEq)]
enum Xf {
    None,
    T32 { rows: usize, cols: usize },
    T16 { rows: usize, cols: usize },
}

struct Plan {
    next: u64,
    /// (tensor, destination offset, transform) in file order.
    copies: Vec<(TensorInfo, u64, Xf)>,
}

impl Plan {
    fn reserve(&mut self, bytes: u64) -> Span {
        let offset = self.next;
        self.next = (offset + bytes).div_ceil(ALIGN) * ALIGN;
        Span { offset, bytes }
    }
    fn place(&mut self, t: &TensorInfo, at: u64) {
        self.copies.push((t.clone(), at, Xf::None));
    }
    fn place_t(&mut self, t: &TensorInfo, at: u64, xf: Xf) {
        self.copies.push((t.clone(), at, xf));
    }
}

impl<'g> Weights<'g> {
    /// Loads the checkpoint in `dir`: an OpenVINO IR export (`openvino_language_model.xml`) or safetensors shards.
    pub fn open(gpu: &'g Gpu, m: &ModelDesc, dir: &std::path::Path) -> Result<(Weights<'g>, LoadStats)> {
        if ovir::is_ov(dir) {
            return ov::load_ov(gpu, m, dir);
        }
        let ck = Checkpoint::open(dir)?;
        Weights::load(gpu, m, &ck)
    }

    pub fn load(gpu: &'g Gpu, m: &ModelDesc, ck: &Checkpoint) -> Result<(Weights<'g>, LoadStats)> {
        let c = &m.cfg;
        let lm = "model.language_model";
        let mut plan = Plan { next: 0, copies: vec![] };
        // Dense: everything of the text model that is not a routed expert or the n-gram table.
        let mut dense = HashMap::new();
        // MoE offload: int4 experts in the expert file, CPU_SIDE tensors in process memory
        let offload_on = std::env::var("Q4_OFFLOAD").is_ok_and(|v| v == "1");
        // the vision tower (P7) unless Q4_VISION=0 (with the offload only when asked for: Q4_VISION=1), and the MTP
        // layer (P8) unless Q4_MTP=0
        let vision = std::env::var("Q4_VISION").map_or(!offload_on, |v| v != "0");
        let mtp = std::env::var("Q4_MTP").map_or(true, |v| v != "0");
        let mut names: Vec<&String> = ck
            .tensors
            .keys()
            .filter(|n| vision || !n.starts_with("model.visual"))
            .filter(|n| mtp || !n.starts_with("mtp."))
            .filter(|n| !(offload_on && CPU_SIDE.contains(&n.as_str())))
            .filter(|n| !n.contains(".mlp.experts.") && !n.contains("ngram_embedding.shard_"))
            .collect();
        names.sort();
        // Row-concatenation groups (plan 4.1): tensors with the same K placed back to back, so one GEMV over
        // the group computes all of them (zero-cost concatenation along N).
        let mut groups = HashMap::new();
        // The MTP layer (P8) has an attention layer's tensors under `mtp.layers.0`: it is grouped like one.
        let has_mtp = mtp && ck.tensors.contains_key("mtp.fc_embedding.weight");
        let mut layer_list: Vec<(String, model::LayerKind)> = m.layers.iter().enumerate().map(|(l, k)| (format!("{lm}.layers.{l}"), *k)).collect();
        if has_mtp {
            layer_list.push(("mtp.layers.0".to_string(), model::LayerKind::Attn));
        }
        for (p, kind) in &layer_list {
            let p = p.clone();
            let kind = kind;
            let mut gs: Vec<(String, Vec<String>)> = vec![];
            match kind {
                model::LayerKind::Gdn => gs.push((format!("{p}.gdn_in"), ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                    .iter().map(|x| format!("{p}.linear_attn.{x}.weight")).collect())),
                model::LayerKind::Attn => gs.push((format!("{p}.attn_in"), ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
                    .iter().map(|x| format!("{p}.self_attn.{x}.weight")).collect())),
            }
            gs.push((format!("{p}.moe_in"), ["gate", "shared_expert_gate", "shared_expert.gate_proj", "shared_expert.up_proj"]
                .iter().map(|x| format!("{p}.mlp.{x}.weight")).collect()));
            for b in ["attn_hyper_connection", "mlp_hyper_connection"] {
                gs.push((format!("{p}.{b}.down_inject"), vec![format!("{p}.{b}.input_mix_weight_down.weight"), format!("{p}.{b}.block_inject_weight.weight")]));
            }
            for (gname, members) in gs {
                let total: u64 = members.iter().map(|n| ck.get(n).map(|t| t.nbytes)).sum::<Result<u64>>()?;
                let span = plan.reserve(total);
                let mut at = span.offset;
                for n in &members {
                    let t = ck.get(n)?;
                    plan.place(t, at);
                    dense.insert(n.clone(), Span { offset: at, bytes: t.nbytes });
                    at += t.nbytes;
                }
                groups.insert(gname, span);
            }
        }
        // vision MLP fc2 [1152][4304]: rows padded to K = 4320 (a multiple of the DPAS GEMM's 32-k step), zeroed
        let mut zero_spans = vec![];
        for n in &names {
            if !(n.starts_with("model.visual.blocks.") && n.ends_with(".mlp.linear_fc2.weight")) {
                continue;
            }
            let t = &ck.tensors[*n];
            let (rows, k) = (t.shape[0], t.shape[1]);
            let kp = k.div_ceil(32) * 32;
            let s = plan.reserve(rows * kp * 2);
            for r in 0..rows {
                let mut row = t.clone();
                row.offset = t.offset + r * k * 2;
                row.nbytes = k * 2;
                row.shape = vec![1, k];
                plan.place(&row, s.offset + r * kp * 2);
            }
            zero_spans.push(Span { offset: s.offset, bytes: s.bytes });
            dense.insert((*n).clone(), s);
        }
        for n in names {
            if dense.contains_key(n) {
                continue;
            }
            let t = &ck.tensors[n];
            let s = plan.reserve(t.nbytes);
            plan.place(t, s.offset);
            dense.insert(n.clone(), s);
        }
        // Routed experts, packed per layer.
        let (ne, mi, h) = (c.num_experts as u64, c.moe_intermediate_size as u64, c.hidden_size as u64);
        let mut experts = vec![];
        let nexp = m.layers.len() + has_mtp as usize;
        let mut off_bases = vec![];
        let mut off_group: Option<u32> = None;
        for l in 0..nexp {
            let base = if l < m.layers.len() { format!("{lm}.layers.{l}.mlp.experts") } else { "mtp.layers.0.mlp.experts".to_string() };
            let fmt = if ck.tensors.contains_key(&format!("{base}.0.gate_proj.weight_scale")) {
                ExpertFmt::Mxfp8
            } else if let Some(sc) = ck.tensors.get(&format!("{base}.0.gate_proj.scales")) {
                ExpertFmt::Gptq4 { group: (h / sc.shape[0]) as u32 }
            } else {
                ExpertFmt::Bf16
            };
            match fmt {
                ExpertFmt::Gptq4 { group } => {
                    // the offload's expert-table kernels also take group 32
                    if group != 128 && !(offload_on && group == 32) {
                        bail!("{base}: GPTQ group {group} (the kernels take 128; 32 with Q4_OFFLOAD=1)");
                    }
                    let g = group as u64;
                    // symmetric GPTQ v1: every stored zero 7 (+1 = 8); checked on expert 0's gate and down
                    for t in ["gate_proj", "down_proj"] {
                        let z = ck.get(&format!("{base}.0.{t}.qzeros"))?;
                        let mut b = vec![0u8; z.nbytes as usize];
                        ck.read(z, &mut b)?;
                        if b.iter().any(|&x| x != 0x77) {
                            bail!("{base}: GPTQ zeros other than 8 are not supported");
                        }
                    }
                    if offload_on {
                        if off_bases.len() != l || off_group.is_some_and(|g| g != group) {
                            bail!("Q4_OFFLOAD: layer {l}: int4 group {group}, earlier layers differ");
                        }
                        off_group = Some(group);
                        // desc_act checkpoints (a permuted g_idx) are not supported: expert 0's must be k / group
                        for t in ["gate_proj", "down_proj"] {
                            if let Ok(gi) = ck.get(&format!("{base}.0.{t}.g_idx")) {
                                let mut b = vec![0u8; gi.nbytes as usize];
                                ck.read(gi, &mut b)?;
                                if b.chunks(4).enumerate().any(|(k, v)| i32::from_le_bytes(v.try_into().unwrap()) as u64 != k as u64 / g) {
                                    bail!("{base}: GPTQ g_idx other than k / group (desc_act) is not supported");
                                }
                            }
                        }
                        off_bases.push(base);
                        let none = Span { offset: 0, bytes: 0 };
                        experts.push(ExpertLayer { fmt, gate_up: none, gate_up_scale: none, down: none, down_scale: none });
                        continue;
                    }
                    let gu = plan.reserve(ne * 2 * mi * h / 2);
                    let gus = plan.reserve(ne * 2 * mi * (h / g) * 2);
                    let dn = plan.reserve(ne * h * mi / 2);
                    let dns = plan.reserve(ne * h * (mi / g) * 2);
                    for e in 0..ne {
                        let p = format!("{base}.{e}");
                        let (rh, rm) = ((h / 8) as usize, (mi / 8) as usize);
                        for (i, t) in ["gate_proj", "up_proj"].iter().enumerate() {
                            let i = i as u64;
                            plan.place_t(ck.get(&format!("{p}.{t}.qweight"))?, gu.offset + e * mi * h + i * mi * h / 2, Xf::T32 { rows: rh, cols: mi as usize });
                            plan.place_t(ck.get(&format!("{p}.{t}.scales"))?, gus.offset + (e * 2 + i) * mi * (h / g) * 2, Xf::T16 { rows: (h / g) as usize, cols: mi as usize });
                        }
                        plan.place_t(ck.get(&format!("{p}.down_proj.qweight"))?, dn.offset + e * h * mi / 2, Xf::T32 { rows: rm, cols: h as usize });
                        plan.place_t(ck.get(&format!("{p}.down_proj.scales"))?, dns.offset + e * h * (mi / g) * 2, Xf::T16 { rows: (mi / g) as usize, cols: h as usize });
                    }
                    experts.push(ExpertLayer { fmt, gate_up: gu, gate_up_scale: gus, down: dn, down_scale: dns });
                    continue;
                }
                ExpertFmt::Bf16 => {
                    let gu = plan.reserve(ne * 2 * mi * h * 2);
                    let dn = plan.reserve(ne * h * mi * 2);
                    if let Some(f) = ck.tensors.get(&format!("{base}.gate_up_proj")) {
                        // fused (transformers' Qwen4MoeTextExperts): gate_up_proj [E][2I][H] (gate rows then up), down_proj [E][H][I]
                        plan.place(f, gu.offset);
                        plan.place(ck.get(&format!("{base}.down_proj"))?, dn.offset);
                    } else {
                        for e in 0..ne {
                            let p = format!("{base}.{e}");
                            plan.place(ck.get(&format!("{p}.gate_proj.weight"))?, gu.offset + e * 4 * mi * h);
                            plan.place(ck.get(&format!("{p}.up_proj.weight"))?, gu.offset + e * 4 * mi * h + 2 * mi * h);
                            plan.place(ck.get(&format!("{p}.down_proj.weight"))?, dn.offset + e * 2 * h * mi);
                        }
                    }
                    let none = Span { offset: gu.offset, bytes: 0 };
                    experts.push(ExpertLayer { fmt, gate_up: gu, gate_up_scale: none, down: dn, down_scale: none });
                    continue;
                }
                ExpertFmt::Mxfp8 => {}
            }
            let gu = plan.reserve(ne * 2 * mi * h);
            let gus = plan.reserve(ne * 2 * mi * h / 32);
            let dn = plan.reserve(ne * h * mi);
            let dns = plan.reserve(ne * h * mi / 32);
            for e in 0..ne {
                let p = format!("{base}.{e}");
                let (g, gs) = (ck.get(&format!("{p}.gate_proj.weight"))?, ck.get(&format!("{p}.gate_proj.weight_scale"))?);
                let (u, us) = (ck.get(&format!("{p}.up_proj.weight"))?, ck.get(&format!("{p}.up_proj.weight_scale"))?);
                let (d, ds) = (ck.get(&format!("{p}.down_proj.weight"))?, ck.get(&format!("{p}.down_proj.weight_scale"))?);
                plan.place(g, gu.offset + e * 2 * mi * h);
                plan.place(u, gu.offset + e * 2 * mi * h + mi * h);
                plan.place(gs, gus.offset + e * 2 * mi * h / 32);
                plan.place(us, gus.offset + e * 2 * mi * h / 32 + mi * h / 32);
                plan.place(d, dn.offset + e * h * mi);
                plan.place(ds, dns.offset + e * h * mi / 32);
            }
            experts.push(ExpertLayer { fmt: ExpertFmt::Mxfp8, gate_up: gu, gate_up_scale: gus, down: dn, down_scale: dns });
        }
        // PLE n-gram table: shards in order.
        let pl = format!("{lm}.layers.{}.ple.ple_embedding.ngram_embedding", m.ple_layer);
        let parts = c.split_ngram_parts as u64;
        let first = ck.get(&format!("{pl}.shard_0.weight"))?;
        let rows_per = first.shape[0];
        let width = first.shape[1];
        let ngram_rows = rows_per * parts;
        let ngram_bf16 = format!("{:?}", first.dtype) == "BF16";
        let eb = if ngram_bf16 { 2 } else { 1 };
        let mapped = std::env::var("Q4_PLE_MMAP").map_or(true, |v| v != "0");
        let mut ple_map = None;
        if mapped {
            let mut maps = vec![];
            let (mut data, mut scale, mut ranges) = (vec![], vec![], vec![]);
            for s in 0..parts {
                let w = ck.get(&format!("{pl}.shard_{s}.weight"))?;
                if w.shape[0] != rows_per {
                    bail!("n-gram shard {s} has {} rows, shard 0 has {rows_per}", w.shape[0]);
                }
                data.push(unsafe { map_shard(ck, w.shard, &mut maps)?.add(w.offset as usize) });
                ranges.push((ck.shards[w.shard].clone(), w.offset, w.nbytes));
                if !ngram_bf16 {
                    let sc = ck.get(&format!("{pl}.shard_{s}.weight_scale"))?;
                    scale.push(unsafe { map_shard(ck, sc.shard, &mut maps)?.add(sc.offset as usize) });
                    ranges.push((ck.shards[sc.shard].clone(), sc.offset, sc.nbytes));
                }
            }
            #[cfg(not(unix))]
            let (rd, files) = {
                let mut files: Vec<(usize, Vec<std::fs::File>)> = vec![];
                let mut rd = vec![];
                for s in 0..parts {
                    let w = ck.get(&format!("{pl}.shard_{s}.weight"))?;
                    let sc = if ngram_bf16 { 0 } else { ck.get(&format!("{pl}.shard_{s}.weight_scale"))?.offset };
                    if !ngram_bf16 && ck.get(&format!("{pl}.shard_{s}.weight_scale"))?.shard != w.shard {
                        bail!("n-gram shard {s}: rows and scales in different files");
                    }
                    let fi = match files.iter().position(|f| f.0 == w.shard) {
                        Some(i) => i,
                        None => {
                            files.push((w.shard, (0..PLE_READERS).map(|_| crate::offload::open_unbuffered(&ck.shards[w.shard])).collect::<Result<Vec<_>>>()?));
                            files.len() - 1
                        }
                    };
                    rd.push((fi, w.offset, sc));
                }
                (rd, files.into_iter().map(|f| f.1).collect())
            };
            ple_map = Some(PleMap {
                rows_per,
                row_bytes: (width * eb) as usize,
                scale_bytes: if ngram_bf16 { 0 } else { (width / 32) as usize },
                data,
                scale,
                maps: maps.into_iter().map(|m| (m.1, m.2)).collect(),
                ranges,
                #[cfg(not(unix))]
                rd,
                #[cfg(not(unix))]
                files,
                #[cfg(not(unix))]
                pool: Default::default(),
            });
        }
        let ngram = if mapped { Span { offset: 0, bytes: 0 } } else { plan.reserve(ngram_rows * width * eb) };
        let ngram_scale = if ngram_bf16 || mapped { Span { offset: ngram.offset, bytes: 0 } } else { plan.reserve(ngram_rows * width / 32) };
        for s in (0..parts).filter(|_| !mapped) {
            let w = ck.get(&format!("{pl}.shard_{s}.weight"))?;
            if w.shape[0] != rows_per {
                bail!("n-gram shard {s} has {} rows, shard 0 has {rows_per}", w.shape[0]);
            }
            plan.place(w, ngram.offset + s * rows_per * width * eb);
            if !ngram_bf16 {
                plan.place(ck.get(&format!("{pl}.shard_{s}.weight_scale"))?, ngram_scale.offset + s * rows_per * width / 32);
            }
        }

        // the MTP layer's int4 experts are in the expert file whether or not the MTP layer is loaded (one file)
        let mtp_base = "mtp.layers.0.mlp.experts";
        if offload_on && off_bases.len() == m.layers.len() {
            if let Some(sc) = ck.tensors.get(&format!("{mtp_base}.0.gate_proj.scales")) {
                if off_group == Some((h / sc.shape[0]) as u32) && ck.tensors.contains_key(&format!("{mtp_base}.0.gate_proj.qweight")) {
                    off_bases.push(mtp_base.to_string());
                }
            }
        }
        let offload = if off_bases.is_empty() {
            None
        } else {
            if off_bases.len() < m.layers.len() {
                bail!("Q4_OFFLOAD: only {} of {} layers have int4 experts", off_bases.len(), m.layers.len());
            }
            let path = std::env::var("Q4_EXPERT_FILE").map_or_else(|_| ck.dir.join("q4rt_experts_int4.bin"), std::path::PathBuf::from);
            let g = off_group.unwrap() as usize;
            let sums = crate::offload::expert_file(ck, &path, &off_bases, ne as usize, h as usize, mi as usize, g)?;
            let rec = crate::offload::rec_bytes(h as usize, mi as usize, g);
            Some(crate::offload::OffloadSrc { path, nl: off_bases.len(), nt: m.layers.len(), ne: ne as usize, group: g, rec, sums: std::sync::Arc::new(sums), asym: false })
        };
        let mut cpu = HashMap::new();
        for n in CPU_SIDE.iter().filter(|_| offload_on) {
            if let Some(t) = ck.tensors.get(*n) {
                let mut v = vec![0u8; t.nbytes as usize];
                ck.read(t, &mut v)?;
                cpu.insert(n.to_string(), v);
            }
        }
        let total = plan.next;
        wait_for_memory(total)?;
        let t0 = Instant::now();
        let mut arena = gpu.alloc(MemKind::Host, total as usize, 1 << 21).context("weights arena")?;
        plan.copies.sort_by_key(|(t, _, _)| (t.shard, t.offset));
        let base = arena.as_slice_mut::<u8>();
        for z in &zero_spans {
            base[z.offset as usize..(z.offset + z.bytes) as usize].fill(0);
        }
        let mut tmp = vec![];
        for (t, at, xf) in &plan.copies {
            let dst = &mut base[*at as usize..(*at + t.nbytes) as usize];
            match *xf {
                Xf::None => ck.read(t, dst)?,
                Xf::T32 { rows, cols } | Xf::T16 { rows, cols } => {
                    let es = if matches!(xf, Xf::T32 { .. }) { 4 } else { 2 };
                    tmp.resize(t.nbytes as usize, 0u8);
                    ck.read(t, &mut tmp)?;
                    for r in 0..rows {
                        for c in 0..cols {
                            let (src, d) = ((r * cols + c) * es, (c * rows + r) * es);
                            dst[d..d + es].copy_from_slice(&tmp[src..src + es]);
                        }
                    }
                }
            }
            // only this tensor's pages: a mapped PLE table in the same file keeps its page cache
            ck.drop_range(t);
        }
        if let Some(pm) = ple_map.as_ref().filter(|_| cfg!(unix) && std::env::var("Q4_PLE_PREFETCH").map_or(true, |v| v != "0")) {
            pm.prefetch();
        }
        let stats = LoadStats { bytes: plan.copies.iter().map(|(t, _, _)| t.nbytes).sum(), seconds: t0.elapsed().as_secs_f64() };
        Ok((Weights { arena, dense, groups, experts, ngram, ngram_scale, ngram_rows, ngram_bf16, ple_map, offload, cpu, q4a: Default::default(), ngram_i8: false, head_ov: None, routers_bf16: vec![] }, stats))
    }

    /// Device address of a dense tensor.
    pub fn ptr(&self, name: &str) -> Result<*const std::ffi::c_void> {
        let s = self.dense.get(name).with_context(|| format!("weight {name} not loaded"))?;
        Ok(self.at(s))
    }

    /// Device address of a row-concatenated group.
    pub fn group(&self, name: &str) -> Result<*const std::ffi::c_void> {
        let s = self.groups.get(name).with_context(|| format!("group {name} not loaded"))?;
        Ok(self.at(s))
    }

    pub fn at(&self, s: &Span) -> *const std::ffi::c_void {
        unsafe { (self.arena.ptr as *const u8).add(s.offset as usize) as *const std::ffi::c_void }
    }

    /// Host view of a span (host USM is CPU-readable).
    pub fn bytes(&self, s: &Span) -> &[u8] {
        &self.arena.as_slice::<u8>()[s.offset as usize..(s.offset + s.bytes) as usize]
    }
}
