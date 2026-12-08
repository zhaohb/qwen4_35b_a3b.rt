//! Probes for the Windows port and the MoE offload: the per-layer GPU→host→GPU handoff
//! inside a replayed list, a long host wait (TDR), the allocation limits, and unbuffered reads of expert-sized
//! blocks (`dio`, into an aligned heap buffer and into host USM, checked by a GPU copy). They only measure; nothing
//! in the engine uses them.

use anyhow::{Context, Result, bail};
use serde_json::json;
use std::time::{Duration, Instant};
use ze::{Arg, Gpu, MemKind};

const GIB: usize = 1 << 30;

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// GPU→host→GPU round trip as the offload uses it: `points` times per replayed list, the GPU signals "ready"
/// through a barrier and waits for "done", which a host thread signals as soon as it sees "ready". Reported
/// per point: (list with handoffs − the same list without them) ÷ points.
pub fn handoff(gpu: &Gpu) -> Result<()> {
    let m = gpu.module(kernels::PROBE, "probe")?;
    let k = m.kernel("empty")?;
    let scratch = gpu.alloc(MemKind::Device, 4096, 64)?;
    k.set_group_size(16, 1, 1)?;
    k.set_args(&[Arg::from(&scratch)])?;
    const P: usize = 40;
    let pool = gpu.event_pool(2 * P as u32, false)?;
    let ready: Vec<_> = (0..P).map(|i| pool.event(i as u32)).collect::<ze::Result<_>>()?;
    let done: Vec<_> = (0..P).map(|i| pool.event((P + i) as u32)).collect::<ze::Result<_>>()?;
    let fence = gpu.fence()?;
    let base = gpu.list(true)?;
    let with = gpu.list(true)?;
    for i in 0..P {
        for _ in 0..4 {
            base.launch(&k, [1, 1, 1], None, &[])?;
            with.launch(&k, [1, 1, 1], None, &[])?;
        }
        with.barrier(Some(&ready[i]), &[])?;
        with.wait_events(&[&done[i]])?;
    }
    base.close()?;
    with.close()?;
    let run = |l: &ze::CmdList<'_>, serve: bool| -> Result<f64> {
        let s = Instant::now();
        gpu.submit(l, &fence)?;
        if serve {
            for i in 0..P {
                let t = Instant::now();
                while !ready[i].is_signalled() {
                    if t.elapsed() > Duration::from_secs(5) {
                        bail!("handoff probe: point {i} never signalled");
                    }
                    std::hint::spin_loop();
                }
                done[i].host_signal()?;
            }
        }
        fence.wait()?;
        let us = s.elapsed().as_secs_f64() * 1e6;
        fence.reset()?;
        for e in ready.iter().chain(done.iter()) {
            e.host_reset()?;
        }
        Ok(us)
    };
    let (mut tb, mut tw) = (vec![], vec![]);
    for rep in 0..60 {
        let b = run(&base, false)?;
        let w = run(&with, true)?;
        if rep >= 10 {
            tb.push(b);
            tw.push(w);
        }
    }
    let mut per: Vec<f64> = tw.iter().zip(&tb).map(|(w, b)| (w - b) / P as f64).collect();
    println!(
        "{}",
        json!({"probe": "handoff", "points": P, "list_base_us": pct(&mut tb.clone(), 0.5), "list_with_us": pct(&mut tw.clone(), 0.5),
               "per_point_us_p50": pct(&mut per, 0.5), "per_point_us_p99": pct(&mut per, 0.99)})
    );
    Ok(())
}

/// The GPU waiting `secs` on a host-signalled event (a disk stall during an offload handoff): does the step still
/// finish, or does the driver's watchdog (TDR) end it?
pub fn tdr(gpu: &Gpu) -> Result<()> {
    let pool = gpu.event_pool(1, false)?;
    let done = pool.event(0)?;
    let fence = gpu.fence()?;
    for secs in [1.0f64, 3.0, 5.0] {
        let l = gpu.list(true)?;
        l.wait_events(&[&done])?;
        l.close()?;
        let s = Instant::now();
        gpu.submit(&l, &fence)?;
        std::thread::sleep(Duration::from_secs_f64(secs));
        done.host_signal()?;
        let r = fence.wait();
        println!("{}", json!({"probe": "tdr", "host_wait_s": secs, "ok": r.is_ok(), "total_s": s.elapsed().as_secs_f64(),
                              "error": r.as_ref().err().map(|e| e.to_string())}));
        r?;
        fence.reset()?;
        done.host_reset()?;
    }
    Ok(())
}

/// Largest single host-USM allocation (bisection up to 16 GiB) and the total reachable in 1 GiB pieces.
pub fn sweep(gpu: &Gpu) -> Result<()> {
    let (mut lo, mut hi) = (1usize, 16usize);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if gpu.alloc(MemKind::Host, mid * GIB, 1 << 21).is_ok() { lo = mid } else { hi = mid - 1 }
    }
    let mut v = vec![];
    while v.len() < 32 {
        match gpu.alloc(MemKind::Host, GIB, 1 << 21) {
            Ok(b) => v.push(b),
            Err(_) => break,
        }
    }
    println!("{}", json!({"probe": "sweep", "max_single_host_gib": lo, "total_host_gib_in_1gib_pieces": v.len()}));
    Ok(())
}

/// A heap buffer aligned for unbuffered I/O.
struct Aligned {
    p: *mut u8,
    layout: std::alloc::Layout,
}

impl Aligned {
    fn new(size: usize) -> Aligned {
        let layout = std::alloc::Layout::from_size_align(size, 1 << 12).unwrap();
        Aligned { p: unsafe { std::alloc::alloc_zeroed(layout) }, layout }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.p, self.layout) };
    }
}

fn open_unbuffered(path: &str) -> Result<std::fs::File> {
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
    o.open(path).with_context(|| format!("open {path} unbuffered"))
}

/// Unbuffered reads of 1,622,016 B (one int4 expert record) and 4 KiB at random 4 KiB-aligned offsets of `src`,
/// with 1..16 threads (= queue depth), into an aligned heap buffer and into host USM; then a GPU copy of a host-USM
/// block is compared with the CPU's view of the same bytes.
pub fn dio(gpu: &Gpu, src: &str) -> Result<()> {
    const EXPERT: usize = 1_622_016;
    let len = std::fs::metadata(src).with_context(|| src.to_string())?.len() as usize;
    if len < 64 * EXPERT {
        bail!("dio probe: {src} is too small (use a model shard)");
    }
    let usm = gpu.alloc(MemKind::Host, 16 * EXPERT.next_multiple_of(4096), 1 << 21)?;
    for (block, reads) in [(EXPERT, 64usize), (4096, 2048)] {
        for target in ["heap", "host_usm"] {
            for qd in [1usize, 4, 8, 16] {
                let t0 = Instant::now();
                let lat: Vec<f64> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..qd)
                        .map(|t| {
                            let usm_p = usm.ptr as usize;
                            s.spawn(move || -> Result<Vec<f64>> {
                                let f = open_unbuffered(src)?;
                                let heap = Aligned::new(block.next_multiple_of(4096));
                                let dst = if target == "heap" { heap.p } else { (usm_p + t * EXPERT.next_multiple_of(4096)) as *mut u8 };
                                let buf = unsafe { std::slice::from_raw_parts_mut(dst, block) };
                                let mut seed = 0x9E37_79B9u64 ^ (t as u64 * 0x1000_0001);
                                let mut out = vec![];
                                for _ in 0..reads / qd {
                                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                    let off = ((seed >> 20) as usize % (len - block)) & !0xfff;
                                    let s = Instant::now();
                                    loader::read_exact_at(&f, buf, off as u64)?;
                                    out.push(s.elapsed().as_secs_f64() * 1e3);
                                }
                                Ok(out)
                            })
                        })
                        .collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap().unwrap_or_default()).collect()
                });
                let sec = t0.elapsed().as_secs_f64();
                let mut l = lat.clone();
                println!(
                    "{}",
                    json!({"probe": "dio", "block": block, "target": target, "qd": qd, "reads": lat.len(),
                           "gbs": (lat.len() * block) as f64 / sec / 1e9, "lat_ms_p50": pct(&mut l, 0.5), "lat_ms_p99": pct(&mut l, 0.99)})
                );
            }
        }
    }
    // GPU view of a block read straight into host USM
    let f = open_unbuffered(src)?;
    let blk = unsafe { std::slice::from_raw_parts_mut(usm.ptr as *mut u8, EXPERT) };
    loader::read_exact_at(&f, blk, 7 * 4096 * 1000)?;
    let mut dst = gpu.alloc(MemKind::Host, EXPERT, 4096)?;
    let l = gpu.immediate_list()?;
    l.copy(dst.ptr, usm.ptr, EXPERT, None, &[])?;
    l.host_sync()?;
    let same = dst.as_slice_mut::<u8>()[..EXPERT] == blk[..];
    println!("{}", json!({"probe": "dio", "check": "gpu_copy_of_unbuffered_read_into_host_usm", "ok": same}));
    Ok(())
}
