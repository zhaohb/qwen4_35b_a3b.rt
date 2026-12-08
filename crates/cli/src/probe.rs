//! Plan P0 probes. Each prints one JSON object per measurement so results can be recorded and
//! compared across driver versions.

use anyhow::{Result, bail};
use serde_json::json;
use std::time::Instant;
use ze::{Arg, Gpu, MemKind};

const GIB: usize = 1 << 30;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

pub fn run(which: &str, alloc_gib: f64) -> Result<()> {
    let gpu = Gpu::open()?;
    let all = which == "all";
    if all || which == "info" {
        info(&gpu);
    }
    if all || which == "gap" {
        gap(&gpu)?;
    }
    if all || which == "bw" {
        bw(&gpu)?;
    }
    if all || which == "fence" {
        fence(&gpu)?;
    }
    if all || which == "alloc" {
        alloc(&gpu, alloc_gib)?;
    }
    if all || which == "gemv" {
        gemv(&gpu)?;
    }
    if all || which == "moe" {
        moe(&gpu)?;
    }
    if all || which == "dpas" {
        dpas(&gpu)?;
    }
    // offload / Windows probes; not part of "all"
    match which {
        "handoff" => crate::probe2::handoff(&gpu)?,
        "tdr" => crate::probe2::tdr(&gpu)?,
        "sweep" => crate::probe2::sweep(&gpu)?,
        _ => {}
    }
    if !all && !["info", "gap", "bw", "fence", "alloc", "gemv", "moe", "dpas", "handoff", "tdr", "sweep"].contains(&which) {
        bail!("unknown probe {which}");
    }
    Ok(())
}

fn info(gpu: &Gpu) {
    let i = &gpu.info;
    println!(
        "{}",
        json!({"probe": "info", "name": i.name, "device_id": format!("0x{:x}", i.device_id), "eu": i.eu_count,
               "clock_mhz": i.core_clock_mhz, "max_alloc_gib": i.max_mem_alloc as f64 / GIB as f64,
               "global_mem_gib": i.global_mem as f64 / GIB as f64, "timer_ns_per_tick": i.timer_ns_per_tick,
               "ts_bits": i.kernel_ts_valid_bits, "ocloc": kernels::OCLOC_VERSION})
    );
}

/// (1) Cost of a launch inside a replayed list, with and without a dependency on the previous launch,
/// the device-side gap between dependent kernels, and the host cost of submitting a 1-launch list.
fn gap(gpu: &Gpu) -> Result<()> {
    let m = gpu.module(kernels::PROBE, "probe")?;
    let k = m.kernel("empty")?;
    let mut scratch = gpu.alloc(MemKind::Device, 4096, 64)?;
    let _ = &mut scratch;
    k.set_group_size(16, 1, 1)?;
    k.set_args(&[Arg::from(&scratch)])?;
    let fence = gpu.fence()?;
    const N: u32 = 256;

    for in_order in [true, false] {
        let list = gpu.list(in_order)?;
        for _ in 0..N {
            list.launch(&k, [1, 1, 1], None, &[])?;
            if !in_order {
                list.barrier(None, &[])?;
            }
        }
        list.close()?;
        let mut t = vec![];
        for rep in 0..23 {
            let s = Instant::now();
            gpu.submit(&list, &fence)?;
            fence.wait()?;
            fence.reset()?;
            if rep >= 3 {
                t.push(s.elapsed().as_secs_f64() * 1e6);
            }
        }
        let us = median(t);
        println!(
            "{}",
            json!({"probe": "gap", "mode": if in_order {"in_order_list"} else {"barrier_list"}, "launches": N,
                   "list_us": us, "us_per_launch": us / N as f64})
        );
    }

    // Device-side: timestamps on every launch of an in-order list.
    let pool = gpu.event_pool(N, true)?;
    let evs: Vec<_> = (0..N).map(|i| pool.event(i)).collect::<ze::Result<_>>()?;
    let list = gpu.list(true)?;
    for e in &evs {
        list.launch(&k, [1, 1, 1], Some(e), &[])?;
    }
    list.close()?;
    gpu.submit(&list, &fence)?;
    fence.wait()?;
    fence.reset()?;
    let mut gaps = vec![];
    let mut durs = vec![];
    for w in evs.windows(2) {
        let (_, end0) = w[0].kernel_ticks()?;
        let (start1, end1) = w[1].kernel_ticks()?;
        gaps.push(start1.wrapping_sub(end0) as f64 * gpu.info.timer_ns_per_tick / 1000.0);
        durs.push(end1.wrapping_sub(start1) as f64 * gpu.info.timer_ns_per_tick / 1000.0);
    }
    println!("{}", json!({"probe": "gap", "mode": "device_timestamps", "median_gap_us": median(gaps), "median_kernel_us": median(durs)}));

    // Host cost of one submit + fence wait for a 1-launch list.
    let one = gpu.list(true)?;
    one.launch(&k, [1, 1, 1], None, &[])?;
    one.close()?;
    let mut t = vec![];
    for rep in 0..203 {
        let s = Instant::now();
        gpu.submit(&one, &fence)?;
        fence.wait()?;
        fence.reset()?;
        if rep >= 3 {
            t.push(s.elapsed().as_secs_f64() * 1e6);
        }
    }
    println!("{}", json!({"probe": "gap", "mode": "submit_1_launch", "median_us": median(t)}));
    Ok(())
}

fn read_kernel_bw(gpu: &Gpu, buf: &ze::Buf<'_>, kname: &str, groups: u32) -> Result<f64> {
    let m = gpu.module(kernels::PROBE, "probe")?;
    let k = m.kernel(kname)?;
    let out = gpu.alloc(MemKind::Device, 4096, 64)?;
    k.set_group_size(256, 1, 1)?;
    let n = if kname == "read_block" { buf.size / 4 } else { buf.size / 16 };
    k.set_args(&[Arg::from(buf), Arg::U64(n as u64), Arg::from(&out)])?;
    let pool = gpu.event_pool(1, true)?;
    let ev = pool.event(0)?;
    let list = gpu.immediate_list()?;
    let mut t = vec![];
    for rep in 0..8 {
        ev.host_reset()?;
        list.launch(&k, [groups, 1, 1], Some(&ev), &[])?;
        list.host_sync()?;
        if rep >= 2 {
            t.push(ev.kernel_ns()?);
        }
    }
    Ok(buf.size as f64 / median(t))
}

/// (2) Read bandwidth by USM kind and grid size; block reads vs plain vector loads.
fn bw(gpu: &Gpu) -> Result<()> {
    let size = GIB;
    for kind in [MemKind::Device, MemKind::Host, MemKind::Shared] {
        let buf = gpu.alloc(kind, size, 4096)?;
        let init = gpu.immediate_list()?;
        init.fill(buf.ptr, 0x01020304, size)?;
        init.host_sync()?;
        for kname in ["read_block", "read_vec"] {
            let mut best = (0.0, 0);
            let mut row = serde_json::Map::new();
            for groups in [96u32, 192, 384, 768, 1536, 3072] {
                let gbs = read_kernel_bw(gpu, &buf, kname, groups)?;
                row.insert(groups.to_string(), json!((gbs * 10.0).round() / 10.0));
                if gbs > best.0 {
                    best = (gbs, groups);
                }
            }
            println!(
                "{}",
                json!({"probe": "bw", "mem": format!("{kind:?}"), "kernel": kname, "gbs_by_groups": row,
                       "best_gbs": (best.0 * 10.0).round() / 10.0, "best_groups": best.1})
            );
        }
    }
    Ok(())
}

/// (2b) Read bandwidth on real data. A constant-filled buffer reads unrealistically fast, so this measures
/// what random bytes and the model's own weight bytes get. `src` is "random" or "<file>@<offset>".
pub fn bw_data(src: &str) -> Result<()> {
    let gpu = Gpu::open()?;
    let size = GIB;
    let mut host = gpu.alloc(MemKind::Host, size, 4096)?;
    {
        let h = host.as_slice_mut::<u64>();
        if src == "random" {
            let mut x: u64 = 0x9e3779b97f4a7c15;
            for w in h.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *w = x;
            }
        } else {
            use std::io::{Read, Seek, SeekFrom};
            let (path, off) = src.rsplit_once('@').unwrap_or((src, "0"));
            let mut f = std::fs::File::open(path)?;
            f.seek(SeekFrom::Start(off.parse()?))?;
            let bytes = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, size) };
            f.read_exact(bytes)?;
        }
    }
    for kind in [MemKind::Device, MemKind::Shared, MemKind::Host] {
        let dst = if kind == MemKind::Host { None } else { Some(gpu.alloc(kind, size, 4096)?) };
        let buf = match &dst {
            Some(d) => {
                let l = gpu.immediate_list()?;
                l.copy(d.ptr, host.ptr, size, None, &[])?;
                l.host_sync()?;
                d
            }
            None => &host,
        };
        let gbs = read_kernel_bw(&gpu, buf, "read_block", 1536)?;
        println!("{}", json!({"probe": "bw_data", "src": src, "mem": format!("{kind:?}"), "gbs": (gbs * 10.0).round() / 10.0}));
    }
    Ok(())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn e4m3_to_f64(b: u8) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f64;
    s * if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) }
}

/// Runs a closed list `reps` times and returns the median wall time in seconds.
fn time_list(gpu: &Gpu, list: &ze::CmdList<'_>, reps: usize) -> Result<f64> {
    let f = gpu.fence()?;
    let mut t = vec![];
    for rep in 0..reps + 2 {
        let s = Instant::now();
        gpu.submit(list, &f)?;
        f.wait()?;
        f.reset()?;
        if rep >= 2 {
            t.push(s.elapsed().as_secs_f64());
        }
    }
    Ok(median(t))
}

/// (4) BF16 GEMV at M = 1 on the model's real shapes: rows per sub-group x K split, weights rotated through
/// enough copies (>= 512 MB) that nothing is served from cache, launches dependent in one in-order list
/// (as in the decode step). Reports GB/s of weight bytes, launch cost included.
pub fn gemv(gpu: &Gpu) -> Result<()> {
    let shapes: &[(&str, u32, u32)] = &[
        ("gdn_in_qkvzab", 12352, 2048),
        ("attn_in_qkv_idx", 9856, 2048),
        ("gdn_out", 2048, 4096),
        ("o_proj", 2048, 4096),
        ("hc_down", 256, 8192),
        ("hc_up", 8192, 256),
        ("router_shared", 1281, 2048),
        ("kv_small", 512, 2048),
        ("lm_head", 248320, 2048),
    ];
    let mods = [(1u32, gpu.module(kernels::GEMV_R1, "gemv_r1")?), (2, gpu.module(kernels::GEMV_R2, "gemv_r2")?), (4, gpu.module(kernels::GEMV_R4, "gemv_r4")?)];
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for &(name, n, k) in shapes {
        let bytes = n as usize * k as usize * 2;
        let copies = (512 * (1 << 20) / bytes).max(1);
        let mut host = gpu.alloc(MemKind::Host, bytes, 4096)?;
        for w in host.as_slice_mut::<u16>() {
            let r = rng.next();
            *w = 0x3C00 | (r as u16 & 0x81FF);
        }
        let mut xh = gpu.alloc(MemKind::Host, k as usize * 2, 4096)?;
        for w in xh.as_slice_mut::<u16>() {
            let r = rng.next();
            *w = 0x3F00 | (r as u16 & 0x80FF);
        }
        let init = gpu.immediate_list()?;
        let mut ws = vec![];
        for _ in 0..copies {
            let d = gpu.alloc(MemKind::Device, bytes, 4096)?;
            init.copy(d.ptr, host.ptr, bytes, None, &[])?;
            ws.push(d);
        }
        init.host_sync()?;
        let launches = copies.max(4);
        let mut best = (0.0f64, String::new());
        let mut row = serde_json::Map::new();
        for (rows, m) in &mods {
            let kern = m.kernel("gemv_bf16")?;
            kern.set_group_size(256, 1, 1)?;
            for ks in [1u32, 2, 4, 8, 16] {
                if k % (ks * 128) != 0 {
                    continue;
                }
                let mut y = gpu.alloc(MemKind::Shared, (n * ks) as usize * 4, 4096)?;
                let nblocks = n.div_ceil(*rows);
                let groups = (nblocks * ks).div_ceil(16);
                let list = gpu.list(true)?;
                for l in 0..launches {
                    kern.set_args(&[Arg::from(&ws[l % copies]), Arg::from(&xh), Arg::from(&y), Arg::U32(n), Arg::U32(k), Arg::U32(ks)])?;
                    list.launch(&kern, [groups, 1, 1], None, &[])?;
                }
                list.close()?;
                let sec = time_list(gpu, &list, 5)?;
                let gbs = (launches * bytes) as f64 / sec / 1e9;
                // Check 8 rows against the CPU (sum of the K-slice partials).
                let yv = y.as_slice_mut::<f32>();
                let wv = host.as_slice::<u16>();
                let xv = xh.as_slice::<u16>();
                let mut max_rel = 0.0f64;
                for r in (0..n).step_by((n / 8).max(1) as usize).take(8) {
                    let refv: f64 = (0..k).map(|i| bf16_to_f32(wv[(r * k + i) as usize]) as f64 * bf16_to_f32(xv[i as usize]) as f64).sum();
                    let got: f64 = (0..ks).map(|s| yv[(s * n + r) as usize] as f64).sum();
                    max_rel = max_rel.max((got - refv).abs() / refv.abs().max(1e-3));
                }
                let key = format!("r{rows}_k{ks}");
                row.insert(key.clone(), json!({"gbs": (gbs * 10.0).round() / 10.0, "max_rel_err": max_rel}));
                if gbs > best.0 {
                    best = (gbs, key);
                }
            }
        }
        println!(
            "{}",
            json!({"probe": "gemv", "shape": name, "n": n, "k": k, "mb": bytes as f64 / 1e6, "launches": launches,
                   "best_gbs": (best.0 * 10.0).round() / 10.0, "best": best.1, "variants": row})
        );
    }
    Ok(())
}

/// (3) Routed-expert GEMV on MXFP8 at the real shapes (gate||up 1024 x 2048 and down 2048 x 512 per expert,
/// 8 of 256 experts per launch, 40 launches with different experts like 40 layers), exact shift decode.
/// Compared with the pure-read probe of the same pool.
pub fn moe(gpu: &Gpu) -> Result<()> {
    let mods = [
        ("r1_half2", gpu.module(kernels::MOE_R1, "moe_r1")?),
        ("r2_half2", gpu.module(kernels::MOE_R2, "moe_r2")?),
        ("r4_half2", gpu.module(kernels::MOE_R4, "moe_r4")?),
        ("r2_bytewise", gpu.module(kernels::MOE_R2_BYTE, "moe_r2_byte")?),
    ];
    let mut rng = Rng(0x0dd_c0ffee_1234);
    for &(name, rows, k) in &[("gate_up", 1024u32, 2048u32), ("down", 2048, 512)] {
        const NE: usize = 256;
        const L: usize = 40;
        let wbytes = NE * rows as usize * k as usize;
        let sbytes = wbytes / 32;
        let mut wh = gpu.alloc(MemKind::Host, wbytes, 4096)?;
        for b in wh.as_slice_mut::<u8>() {
            let mut v = rng.next() as u8;
            if v & 0x7F == 0x7F {
                v ^= 1;
            }
            *b = v;
        }
        let mut sh = gpu.alloc(MemKind::Host, sbytes, 4096)?;
        for s in sh.as_slice_mut::<u8>() {
            *s = 120 + (rng.next() % 11) as u8;
        }
        let mut xh = gpu.alloc(MemKind::Host, k as usize * 4, 4096)?;
        for v in xh.as_slice_mut::<f32>() {
            *v = ((rng.next() % 2001) as f32 - 1000.0) / 1000.0;
        }
        let mut idh = gpu.alloc(MemKind::Host, L * 8 * 4, 4096)?;
        for (i, id) in idh.as_slice_mut::<i32>().iter_mut().enumerate() {
            *id = ((i * 37 + (i / 8) * 11) % NE) as i32;
        }
        let w = gpu.alloc(MemKind::Device, wbytes, 4096)?;
        let s = gpu.alloc(MemKind::Device, sbytes, 4096)?;
        let init = gpu.immediate_list()?;
        init.copy(w.ptr, wh.ptr, wbytes, None, &[])?;
        init.copy(s.ptr, sh.ptr, sbytes, None, &[])?;
        init.host_sync()?;
        let mut y = gpu.alloc(MemKind::Shared, 8 * rows as usize * 4, 4096)?;
        let per_launch = 8 * rows as usize * (k as usize + k as usize / 32);
        let mut row = serde_json::Map::new();
        for (vname, m) in &mods {
            let rows_per_sg: u32 = vname[1..2].parse().unwrap();
            let kern = m.kernel("moe_fp8")?;
            kern.set_group_size(256, 1, 1)?;
            let groups = (8 * rows / rows_per_sg).div_ceil(16);
            let list = gpu.list(true)?;
            for l in 0..L {
                let ids_ptr = unsafe { (idh.ptr as *mut i32).add(l * 8) } as *const std::ffi::c_void;
                kern.set_args(&[Arg::from(&w), Arg::from(&s), Arg::Ptr(ids_ptr), Arg::from(&xh), Arg::from(&y), Arg::U32(rows), Arg::U32(k)])?;
                list.launch(&kern, [groups, 1, 1], None, &[])?;
            }
            list.close()?;
            let sec = time_list(gpu, &list, 5)?;
            let gbs = (L * per_launch) as f64 / sec / 1e9;
            // y holds the last launch: check against an f64 reference of the exact E4M3 x E8M0 values.
            let ids = &idh.as_slice::<i32>()[(L - 1) * 8..L * 8];
            let (wv, sv, xv, yv) = (wh.as_slice::<u8>(), sh.as_slice::<u8>(), xh.as_slice::<f32>(), y.as_slice_mut::<f32>());
            let mut max_rel = 0.0f64;
            for e in 0..8 {
                for r in [0u32, rows / 2, rows - 1] {
                    let rowi = ids[e] as usize * rows as usize + r as usize;
                    let refv: f64 = (0..k as usize)
                        .map(|i| {
                            e4m3_to_f64(wv[rowi * k as usize + i]) * 2f64.powi(sv[rowi * (k as usize / 32) + i / 32] as i32 - 127) * xv[i] as f64
                        })
                        .sum();
                    let got = yv[e * rows as usize + r as usize] as f64;
                    max_rel = max_rel.max((got - refv).abs() / refv.abs().max(1e-6));
                }
            }
            row.insert(vname.to_string(), json!({"gbs": (gbs * 10.0).round() / 10.0, "max_rel_err": max_rel}));
        }
        let read = read_kernel_bw(gpu, &w, "read_block", 1536)?;
        println!(
            "{}",
            json!({"probe": "moe", "shape": name, "rows_per_expert": rows, "k": k, "mb_per_launch": per_launch as f64 / 1e6,
                   "pure_read_gbs": (read * 10.0).round() / 10.0, "variants": row})
        );
    }
    Ok(())
}

fn f16_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f64;
    s * if e == 0 { m / 1024.0 * 2f64.powi(-14) } else { (1.0 + m / 1024.0) * 2f64.powi(e - 15) }
}

/// (7) DPAS + 2D block IO on Xe3: operand layouts, bf16/fp16 subnormal operands (the FP8 -> bf16 / fp16
/// decode for prefill produces them), and sustained DPAS throughput.
pub fn dpas(gpu: &Gpu) -> Result<()> {
    let m = gpu.module(kernels::DPAS, "dpas")?;
    let mut rng = Rng(0x5eed_d9a5_0000_0001);
    // cases: (name, kernel, A element generator, B element generator, is_f16)
    type Gen = fn(&mut Rng) -> u16;
    let normal_bf16: Gen = |r| 0x3C00 | (r.next() as u16 & 0x81FF);
    // bf16 subnormals as produced by E4M3 subnormals shifted into bf16 (exponent field 0).
    let sub_bf16: Gen = |r| ((r.next() as u16 & 0x7) << 4) | 0x0000 | (r.next() as u16 & 0x8000);
    let big_bf16: Gen = |r| 0x7100 | (r.next() as u16 & 0x007F); // ~2^99
    let normal_f16: Gen = |r| 0x3800 | (r.next() as u16 & 0x83FF);
    // fp16 subnormals as produced by E4M3 subnormals shifted into fp16 (x 2^-8).
    let sub_f16: Gen = |r| ((r.next() as u16 & 0x7) << 7) | (r.next() as u16 & 0x8000);
    let big_f16: Gen = |r| 0x6000 | (r.next() as u16 & 0x03FF); // ~2^9
    let cases: [(&str, &str, Gen, Gen, bool); 6] = [
        ("bf16_manual", "dpas_manual", normal_bf16, normal_bf16, false),
        ("bf16_block2d", "dpas_block2d", normal_bf16, normal_bf16, false),
        ("bf16_subnormal_A", "dpas_manual", sub_bf16, big_bf16, false),
        ("bf16_subnormal_A_block2d", "dpas_block2d", sub_bf16, big_bf16, false),
        ("f16_manual", "dpas_manual_f16", normal_f16, normal_f16, true),
        ("f16_subnormal_A", "dpas_manual_f16", sub_f16, big_f16, true),
    ];
    for (name, kname, ga, gb, f16) in cases {
        let block = kname.ends_with("block2d");
        let cols = if block { 32 } else { 16 };
        let mut a = gpu.alloc(MemKind::Shared, 8 * cols * 2, 4096)?;
        let mut b = gpu.alloc(MemKind::Shared, 16 * cols * 2, 4096)?;
        let c = gpu.alloc(MemKind::Shared, 8 * 16 * 4, 4096)?;
        for v in a.as_slice_mut::<u16>() {
            *v = ga(&mut rng);
        }
        for v in b.as_slice_mut::<u16>() {
            *v = gb(&mut rng);
        }
        let k = m.kernel(kname)?;
        k.set_group_size(16, 1, 1)?;
        k.set_args(&[Arg::from(&a), Arg::from(&b), Arg::from(&c)])?;
        let l = gpu.immediate_list()?;
        l.launch(&k, [1, 1, 1], None, &[])?;
        l.host_sync()?;
        let conv = |h: u16| if f16 { f16_to_f64(h) } else { bf16_to_f32(h) as f64 };
        let (av, bv, cv) = (a.as_slice::<u16>(), b.as_slice::<u16>(), c.as_slice::<f32>());
        let mut max_rel = 0.0f64;
        let mut zeros = 0;
        for mi in 0..8 {
            for n in 0..16 {
                let refv: f64 = (0..16).map(|kk| conv(av[mi * cols + kk]) * conv(bv[kk * cols + n])).sum();
                let got = cv[mi * 16 + n] as f64;
                if got == 0.0 && refv != 0.0 {
                    zeros += 1;
                }
                max_rel = max_rel.max((got - refv).abs() / refv.abs().max(1e-30));
            }
        }
        println!("{}", json!({"probe": "dpas", "case": name, "max_rel_err": max_rel, "flushed_to_zero": zeros}));
    }
    // Throughput.
    let k = m.kernel("dpas_peak")?;
    let out = gpu.alloc(MemKind::Device, 4096, 64)?;
    k.set_group_size(256, 1, 1)?;
    let pool = gpu.event_pool(1, true)?;
    let ev = pool.event(0)?;
    let l = gpu.immediate_list()?;
    for groups in [96u32, 192, 384, 768] {
        let iters = 4096u32;
        k.set_args(&[Arg::from(&out), Arg::U32(iters)])?;
        let mut t = vec![];
        for rep in 0..6 {
            ev.host_reset()?;
            l.launch(&k, [groups, 1, 1], Some(&ev), &[])?;
            l.host_sync()?;
            if rep >= 1 {
                t.push(ev.kernel_ns()?);
            }
        }
        let flops = groups as f64 * 16.0 * iters as f64 * 8.0 * 4096.0;
        println!("{}", json!({"probe": "dpas", "case": "peak_bf16", "groups": groups, "tflops": flops / median(t) / 1e3}));
    }
    Ok(())
}

/// (5) Waiting for the step: blocking fence vs host spin. Compares achieved GPU bandwidth, since the CPU
/// and the GPU share one package power limit.
fn fence(gpu: &Gpu) -> Result<()> {
    let size = GIB;
    let buf = gpu.alloc(MemKind::Device, size, 4096)?;
    let init = gpu.immediate_list()?;
    init.fill(buf.ptr, 0x01020304, size)?;
    init.host_sync()?;
    let m = gpu.module(kernels::PROBE, "probe")?;
    let k = m.kernel("read_block")?;
    let out = gpu.alloc(MemKind::Device, 4096, 64)?;
    k.set_group_size(256, 1, 1)?;
    k.set_args(&[Arg::from(&buf), Arg::U64((size / 4) as u64), Arg::from(&out)])?;
    let list = gpu.list(true)?;
    const REPS: usize = 4;
    for _ in 0..REPS {
        list.launch(&k, [768, 1, 1], None, &[])?;
    }
    list.close()?;
    let f = gpu.fence()?;
    for spin in [false, true, false, true] {
        let mut t = vec![];
        for rep in 0..12 {
            let s = Instant::now();
            gpu.submit(&list, &f)?;
            if spin { f.spin()? } else { f.wait()? }
            f.reset()?;
            if rep >= 2 {
                t.push(s.elapsed().as_secs_f64());
            }
        }
        let sec = median(t);
        println!(
            "{}",
            json!({"probe": "fence", "wait": if spin {"spin"} else {"blocking"},
                   "gbs_incl_submit": (REPS * size) as f64 / sec / 1e9, "ms": sec * 1e3})
        );
    }
    Ok(())
}

/// (6) One large stateless buffer: allocate, fill, and read back words beyond 4 GB from a kernel.
fn alloc(gpu: &Gpu, gib: f64) -> Result<()> {
    let size = (gib * GIB as f64) as usize & !0xfff;
    let s = Instant::now();
    let buf = gpu.alloc(MemKind::Device, size, 1 << 21)?;
    let alloc_ms = s.elapsed().as_secs_f64() * 1e3;
    let list = gpu.immediate_list()?;
    let s = Instant::now();
    list.fill(buf.ptr, 0x5a5a5a5a, size)?;
    list.host_sync()?;
    let fill_gbs = size as f64 / s.elapsed().as_secs_f64() / 1e9;
    // Mark distinct words past 4 GB, then read them back through a kernel with 64-bit indices.
    let mut out = gpu.alloc(MemKind::Host, 4096, 64)?;
    let m = gpu.module(kernels::PROBE, "probe")?;
    let k = m.kernel("peek")?;
    k.set_group_size(1, 1, 1)?;
    let n_words = size / 4;
    let mut ok = true;
    let mut checked = vec![];
    for idx in [0usize, (1 << 30) + 7, n_words / 2 + 3, n_words - 1] {
        let marker: u32 = 0xc0de0000 | (idx as u32 & 0xffff);
        let dst = unsafe { (buf.ptr as *mut u32).add(idx) } as *mut std::ffi::c_void;
        list.fill(dst, marker, 4)?;
        list.host_sync()?;
        k.set_args(&[Arg::from(&buf), Arg::U64(idx as u64), Arg::from(&out)])?;
        list.launch(&k, [1, 1, 1], None, &[])?;
        list.host_sync()?;
        let got = out.as_slice_mut::<u32>()[0];
        ok &= got == marker;
        checked.push(json!({"byte_offset_gib": (idx * 4) as f64 / GIB as f64, "ok": got == marker}));
    }
    println!(
        "{}",
        json!({"probe": "alloc", "gib": size as f64 / GIB as f64, "alloc_ms": alloc_ms, "fill_gbs": fill_gbs,
               "stateless_ok": ok, "checks": checked})
    );
    Ok(())
}
