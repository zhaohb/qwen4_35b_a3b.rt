//! Unbuffered expert reads on a thread pool (no page cache). Measured on a laptop NVMe disk: 0.63 ms per record at
//! queue depth 1, the disk's 4.3 GB/s from depth 4, so the misses of a layer and the prefetches are read in parallel.

use anyhow::{Context, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Opens `path` for unbuffered reads (FILE_FLAG_NO_BUFFERING / O_DIRECT): offsets, sizes and buffers 4 KiB-aligned.
pub fn open_unbuffered(path: &std::path::Path) -> Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        o.custom_flags(0x2000_0000); // FILE_FLAG_NO_BUFFERING
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(0o40000); // O_DIRECT
    }
    o.open(path).with_context(|| format!("open {} unbuffered", path.display()))
}

/// State of one read: in flight, done or failed.
#[derive(Clone)]
pub struct Flag(Arc<AtomicU8>);

const PENDING: u8 = 0;
const DONE: u8 = 1;
const FAILED: u8 = 2;

impl Flag {
    pub fn pending(&self) -> bool {
        self.0.load(Ordering::Acquire) == PENDING
    }

    /// Spins until the read ends (the reads take ~1 ms: a sleep would cost more than it saves).
    pub fn wait(&self, timeout: std::time::Duration) -> Result<()> {
        let t = std::time::Instant::now();
        loop {
            match self.0.load(Ordering::Acquire) {
                DONE => return Ok(()),
                FAILED => anyhow::bail!("an expert read failed (see the error above)"),
                _ if t.elapsed() >= timeout => anyhow::bail!("an expert read took over {timeout:?}"),
                _ => std::hint::spin_loop(),
            }
        }
    }
}

struct Job {
    dst: usize,
    off: u64,
    len: usize,
    /// Expected checksum (store::sum64) of the bytes.
    sum: Option<u64>,
    flag: Flag,
}

/// A 4 KiB-aligned heap buffer (the bounce buffer of a reader thread).
struct Aligned(*mut u8, std::alloc::Layout);

impl Aligned {
    fn new(len: usize) -> Aligned {
        let l = std::alloc::Layout::from_size_align(len.max(4096), 4096).unwrap();
        Aligned(unsafe { std::alloc::alloc(l) }, l)
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.0, self.1) };
    }
}

/// One read: straight into the destination, or (when the OS refuses unbuffered DMA into it, e.g. O_DIRECT into
/// GPU-mapped memory on some Linux drivers) through an aligned bounce buffer; then the checksum, with one retry.
fn read_job(f: &std::fs::File, job: &Job, bounce: &mut Option<Aligned>) -> Result<()> {
    let dst = unsafe { std::slice::from_raw_parts_mut(job.dst as *mut u8, job.len) };
    for attempt in 0..2 {
        let direct = bounce.is_none() && loader::read_exact_at(f, dst, job.off).is_ok();
        if !direct {
            let b = bounce.get_or_insert_with(|| Aligned::new(job.len));
            if b.1.size() < job.len {
                *b = Aligned::new(job.len);
            }
            let tmp = unsafe { std::slice::from_raw_parts_mut(b.0, job.len) };
            loader::read_exact_at(f, tmp, job.off).with_context(|| format!("read at {}", job.off))?;
            dst.copy_from_slice(tmp);
        }
        match job.sum {
            Some(s) if super::store::sum64(dst) != s => {
                if attempt == 1 {
                    anyhow::bail!("checksum mismatch at {} (expert file damaged? delete it and its .meta to rebuild)", job.off);
                }
            }
            _ => return Ok(()),
        }
    }
    unreachable!()
}

/// `n` reader threads with a file handle each, taking jobs from one queue; reads of whole records are checked
/// against `sums` (record i at i * rec).
pub struct Io {
    tx: Option<std::sync::mpsc::Sender<Job>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    sums: Option<(Arc<Vec<u64>>, usize)>,
}

impl Io {
    pub fn new(path: &std::path::Path, n: usize, sums: Option<(Arc<Vec<u64>>, usize)>) -> Result<Io> {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let rx = Arc::new(std::sync::Mutex::new(rx));
        let mut threads = vec![];
        for _ in 0..n.max(1) {
            let f = open_unbuffered(path)?;
            let rx = rx.clone();
            threads.push(std::thread::spawn(move || {
                let mut bounce = None;
                loop {
                    // the lock is released at the end of this statement, before the read
                    let Ok(job) = rx.lock().unwrap().recv() else { return };
                    let r = read_job(&f, &job, &mut bounce);
                    if let Err(e) = &r {
                        eprintln!("offload: expert read: {e:#}");
                    }
                    job.flag.0.store(if r.is_ok() { DONE } else { FAILED }, Ordering::Release);
                }
            }));
        }
        Ok(Io { tx: Some(tx), threads, sums })
    }

    /// Queues a read of `len` bytes at `off` into `dst` (which must stay valid until the flag is no longer pending).
    pub fn submit(&self, dst: *mut u8, off: u64, len: usize) -> Flag {
        let flag = Flag(Arc::new(AtomicU8::new(PENDING)));
        let sum = self.sums.as_ref().filter(|(_, rec)| len == *rec && off % *rec as u64 == 0).and_then(|(s, rec)| s.get((off / *rec as u64) as usize).copied());
        if self.tx.as_ref().unwrap().send(Job { dst: dst as usize, off, len, sum, flag: flag.clone() }).is_err() {
            flag.0.store(FAILED, Ordering::Release);
        }
        flag
    }
}

impl Drop for Io {
    fn drop(&mut self) {
        // the queued reads finish first: their destinations must outlive the pool
        self.tx.take();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
