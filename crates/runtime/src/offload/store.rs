//! The expert file (one record per int4 expert, written once from the checkpoint) and the heat file (expert use
//! counts of calibration runs, the T0 ranking).

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// Bytes of one int4 expert record: I = 512, H = 2048, group 128: 1,048,576 + 32,768 + 524,288 + 16,384 = 1,622,016
/// (396 x 4 KiB); group 32: 1,769,472 (432 x 4 KiB). Layout: gate||up words [2I][K/8], their fp16 scales [2I][K/G],
/// down words [H][I/8], down scales [H][I/G] (what the `_t` kernels address).
pub fn rec_bytes(h: usize, mi: usize, group: usize) -> usize {
    mi * h + 2 * mi * (h / group) * 2 + h * mi / 2 + h * (mi / group) * 2
}

/// Bytes of an asymmetric int4 record (OpenVINO, group 128): the group-128 layout above followed by the zero points,
/// gate||up [2I][K/128] then down [H][I/128], 4 bits each, low nibble first: 1,634,304 = 399 x 4 KiB.
pub fn rec_bytes_asym(h: usize, mi: usize) -> usize {
    rec_bytes(h, mi, 128) + (2 * mi * (h / 128) + h * (mi / 128)) / 2
}

const HEAT_MAGIC: &[u8; 8] = b"Q4HEAT1\0";

/// The heat file of an expert file: Q4_EXPERT_HEAT, else q4rt_expert_heat.bin beside it.
pub fn heat_path(expert_file: &Path) -> PathBuf {
    std::env::var("Q4_EXPERT_HEAT").map_or_else(|_| expert_file.with_file_name("q4rt_expert_heat.bin"), PathBuf::from)
}

/// Adds `counts` (per layer x expert) to the heat file `path` (created if missing).
pub fn add_heat(path: &Path, nl: usize, ne: usize, counts: &[u64]) -> Result<()> {
    let mut c = read_heat(path, nl, ne)?.unwrap_or_else(|| vec![0; nl * ne]);
    for (a, b) in c.iter_mut().zip(counts) {
        *a += b;
    }
    let mut out = Vec::with_capacity(16 + 8 * c.len());
    out.extend_from_slice(HEAT_MAGIC);
    out.extend_from_slice(&(nl as u32).to_le_bytes());
    out.extend_from_slice(&(ne as u32).to_le_bytes());
    for v in c {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).with_context(|| path.display().to_string())
}

/// Use counts per (layer, expert) from a heat file ("Q4HEAT1\0", layers u32, experts u32, counts u64); None if absent.
/// A file of fewer layers (written before the MTP layer's experts joined the expert file) fills the first layers.
pub fn read_heat(path: &Path, nl: usize, ne: usize) -> Result<Option<Vec<u64>>> {
    let Ok(b) = std::fs::read(path) else { return Ok(None) };
    let fl = if b.len() >= 16 { u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize } else { 0 };
    if &b[..8.min(b.len())] != HEAT_MAGIC || fl == 0 || fl > nl || b.len() != 16 + 8 * fl * ne || b[12..16] != (ne as u32).to_le_bytes() {
        bail!("{}: not a heat file for {nl} layers x {ne} experts", path.display());
    }
    let mut c: Vec<u64> = b[16..].chunks(8).map(|v| u64::from_le_bytes(v.try_into().unwrap())).collect();
    c.resize(nl * ne, 0);
    Ok(Some(c))
}

/// A record's checksum: four interleaved xxh64-style lanes over its 8-byte words, merged (fast enough to check
/// every read on the I/O threads: ~0.1-0.3 ms per 1.6-1.8 MB record).
pub fn sum64(b: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let mut v = [P1, P2, P1 ^ P2, P1.wrapping_add(P2)];
    let mut chunks = b.chunks_exact(32);
    for c in &mut chunks {
        for (j, lane) in v.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * j..8 * j + 8].try_into().unwrap());
            *lane = lane.wrapping_add(w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        }
    }
    let mut h = v.iter().fold(b.len() as u64, |h, &x| (h ^ x.wrapping_mul(P2).rotate_left(31)).wrapping_mul(P1));
    for &x in chunks.remainder() {
        h = (h ^ x as u64).wrapping_mul(P1);
    }
    h ^ (h >> 33)
}

const META_MAGIC: &[u8; 8] = b"Q4EXPM1\0";

/// The checkpoint the expert file comes from: every expert tensor's name, shard size, offset and size.
fn fingerprint(ck: &loader::Checkpoint, layer_base: &[String], ne: usize) -> Result<u64> {
    let mut h = 0xcbf29ce484222325u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
    };
    for base in layer_base {
        for e in 0..ne {
            for t in ["gate_proj", "up_proj", "down_proj"] {
                for k in ["qweight", "scales"] {
                    let name = format!("{base}.{e}.{t}.{k}");
                    let ti = ck.get(&name)?;
                    eat(name.as_bytes());
                    eat(&std::fs::metadata(&ck.shards[ti.shard]).map_or(0, |m| m.len()).to_le_bytes());
                    eat(&ti.offset.to_le_bytes());
                    eat(&ti.nbytes.to_le_bytes());
                }
            }
        }
    }
    Ok(h)
}

/// The expert file's metadata (`<file>.meta`): magic, layout (layers, experts, H, I, group, record bytes), source
/// fingerprint, one checksum per record.
struct Meta {
    head: [u64; 7],
    sums: Vec<u64>,
}

fn meta_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".meta");
    PathBuf::from(p)
}

fn read_meta(path: &Path) -> Option<Meta> {
    let b = std::fs::read(meta_path(path)).ok()?;
    if b.len() < 64 || &b[..8] != META_MAGIC {
        return None;
    }
    let w: Vec<u64> = b[8..].chunks_exact(8).map(|v| u64::from_le_bytes(v.try_into().unwrap())).collect();
    let head: [u64; 7] = w[..7].try_into().ok()?;
    Some(Meta { head, sums: w[7..].to_vec() })
}

fn write_meta(path: &Path, m: &Meta) -> Result<()> {
    let mut b = Vec::with_capacity(8 + 8 * (7 + m.sums.len()));
    b.extend_from_slice(META_MAGIC);
    for v in m.head.iter().chain(&m.sums) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let p = meta_path(path);
    std::fs::write(&p, b).with_context(|| p.display().to_string())
}

/// The expert file for these layers of the checkpoint and its record checksums: the existing file when its metadata
/// matches the layout and the checkpoint, else (re)written.
pub fn expert_file(ck: &loader::Checkpoint, path: &Path, layer_base: &[String], ne: usize, h: usize, mi: usize, g: usize) -> Result<Vec<u64>> {
    let rec = rec_bytes(h, mi, g);
    let head = [layer_base.len() as u64, ne as u64, h as u64, mi as u64, g as u64, rec as u64, fingerprint(ck, layer_base, ne)?];
    let want = (layer_base.len() * ne * rec) as u64;
    if let Some(m) = read_meta(path).filter(|m| m.head == head && m.sums.len() == layer_base.len() * ne) {
        if std::fs::metadata(path).is_ok_and(|f| f.len() == want) {
            return Ok(m.sums);
        }
    }
    let sums = build_expert_file(ck, path, layer_base, ne, h, mi, g)?;
    write_meta(path, &Meta { head, sums: sums.clone() })?;
    Ok(sums)
}

/// Writes `nrec` records of `rec` bytes to `path` through a temporary file (unbuffered on Windows: no page cache),
/// `fill(i, record)` producing record i, and returns the record checksums.
fn write_records(path: &Path, nrec: usize, rec: usize, mut fill: impl FnMut(usize, &mut [u8]) -> Result<()>) -> Result<Vec<u64>> {
    let want = (nrec * rec) as u64;
    let mut sums = Vec::with_capacity(nrec);
    // the old file and its metadata go first (a stale one must not survive a failed rewrite; and the space)
    let _ = std::fs::remove_file(meta_path(path));
    let _ = std::fs::remove_file(path);
    let s = std::time::Instant::now();
    eprintln!("offload: writing the expert file {} ({:.1} GB)", path.display(), want as f64 / 1e9);
    let tmp = path.with_extension("tmp");
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        o.custom_flags(0x2000_0000); // FILE_FLAG_NO_BUFFERING: records and the buffer are 4 KiB multiples
    }
    let mut f = o.open(&tmp).with_context(|| tmp.display().to_string())?;
    // 16 records per write from a 4 KiB-aligned buffer
    const N: usize = 16;
    let layout = std::alloc::Layout::from_size_align(N * rec, 4096).unwrap();
    let bp = unsafe { std::alloc::alloc_zeroed(layout) };
    struct Free(*mut u8, std::alloc::Layout);
    impl Drop for Free {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    let _free = Free(bp, layout);
    let buf = unsafe { std::slice::from_raw_parts_mut(bp, N * rec) };
    let mut n = 0;
    for i in 0..nrec {
        let out = &mut buf[n * rec..(n + 1) * rec];
        fill(i, out)?;
        sums.push(sum64(out));
        n += 1;
        if n == N {
            std::io::Write::write_all(&mut f, buf)?;
            n = 0;
        }
    }
    if n > 0 {
        std::io::Write::write_all(&mut f, &buf[..n * rec])?;
    }
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    eprintln!("offload: expert file written in {:.0} s", s.elapsed().as_secs_f64());
    Ok(sums)
}

/// Writes the expert file (all `nl` int4 layers x `ne` experts, one [`rec_bytes`] record each) from the checkpoint
/// and returns the record checksums.
fn build_expert_file(ck: &loader::Checkpoint, path: &Path, layer_base: &[String], ne: usize, h: usize, mi: usize, g: usize) -> Result<Vec<u64>> {
    let rec = rec_bytes(h, mi, g);
    let mut src = vec![];
    // a [rows][cols] matrix of `es`-byte elements into [cols][rows] at dst (as the arena's Xf::T32 / T16)
    let transpose = |src: &[u8], dst: &mut [u8], rows: usize, cols: usize, es: usize| {
        for r in 0..rows {
            for c in 0..cols {
                let (a, b) = ((r * cols + c) * es, (c * rows + r) * es);
                dst[b..b + es].copy_from_slice(&src[a..a + es]);
            }
        }
    };
    write_records(path, layer_base.len() * ne, rec, |i, out| {
        let p = format!("{}.{}", layer_base[i / ne], i % ne);
        let read = |name: &str, src: &mut Vec<u8>| -> Result<()> {
            let t = ck.get(name)?;
            src.resize(t.nbytes as usize, 0);
            ck.read(t, src)
        };
        // gate rows then up rows: qweight [K/8][I] i32 -> [I][K/8]; scales [K/G][I] f16 -> [I][K/G]
        let (gq, gs) = (mi * h / 2, mi * (h / g) * 2);
        for (i, t) in ["gate_proj", "up_proj"].iter().enumerate() {
            read(&format!("{p}.{t}.qweight"), &mut src)?;
            transpose(&src, &mut out[i * gq..(i + 1) * gq], h / 8, mi, 4);
            read(&format!("{p}.{t}.scales"), &mut src)?;
            let o = 2 * gq + i * gs;
            transpose(&src, &mut out[o..o + gs], h / g, mi, 2);
        }
        let dno = 2 * gq + 2 * gs;
        read(&format!("{p}.down_proj.qweight"), &mut src)?;
        transpose(&src, &mut out[dno..dno + h * mi / 2], mi / 8, h, 4);
        read(&format!("{p}.down_proj.scales"), &mut src)?;
        let o = dno + h * mi / 2;
        transpose(&src, &mut out[o..o + h * (mi / g) * 2], mi / g, h, 2);
        Ok(())
    })
}

/// The expert file of an OpenVINO checkpoint: layers `layers` of `ck.experts` (Q4A, group 128) as
/// [`rec_bytes_asym`] records (bytes copied, not requantized: gate rows then up rows, their scales, down, its scales,
/// the gate||up then down zero points); the existing file when its metadata matches.
pub fn expert_file_ov(ck: &ovir::OvCheckpoint, path: &Path, layers: &[usize], ne: usize, h: usize, mi: usize) -> Result<Vec<u64>> {
    let rec = rec_bytes_asym(h, mi);
    // fingerprint: the expert tensors' sources and the IR files' sizes
    let mut fp = 0xcbf29ce484222325u64;
    for &l in layers {
        let x = &ck.experts[l];
        for t in [&x.gate, &x.up, &x.down] {
            for s in [Some(t.q), t.s, t.z].into_iter().flatten() {
                let len = std::fs::metadata(&ck.irs[s.ir].1.bin).map_or(0, |m| m.len());
                for v in [s.off, s.len, len] {
                    for b in v.to_le_bytes() {
                        fp = (fp ^ b as u64).wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
    }
    // group field 128 | 1 << 32: asymmetric (never equal to a GPTQ file's header)
    let head = [layers.len() as u64, ne as u64, h as u64, mi as u64, 128 | (1 << 32), rec as u64, fp];
    let want = (layers.len() * ne * rec) as u64;
    if let Some(m) = read_meta(path).filter(|m| m.head == head && m.sums.len() == layers.len() * ne) {
        if std::fs::metadata(path).is_ok_and(|f| f.len() == want) {
            return Ok(m.sums);
        }
    }
    // one layer's tensors at a time (~0.4 GB), then its 256 records
    let (gq, gs, dq, ds) = (mi * h / 2, mi * (h / 128) * 2, h * mi / 2, h * (mi / 128) * 2);
    let (gz, dz) = (mi * (h / 128) / 2, h * (mi / 128) / 2);
    let mut cur: Option<(usize, Vec<Vec<u8>>)> = None;
    let sums = write_records(path, layers.len() * ne, rec, |i, out| {
        let (li, e) = (i / ne, i % ne);
        if cur.as_ref().is_none_or(|c| c.0 != li) {
            let x = &ck.experts[layers[li]];
            let mut v = vec![];
            for t in [&x.gate, &x.up, &x.down] {
                v.push(ck.read(t.q)?);
                v.push(ck.read(t.s.unwrap())?);
                v.push(ck.read(t.z.unwrap())?);
            }
            cur = Some((li, v));
        }
        let t = &cur.as_ref().unwrap().1;
        // t: gate q, s, z, up q, s, z, down q, s, z
        let mut o = 0;
        for (k, len) in [(0, gq), (3, gq), (1, gs), (4, gs), (6, dq), (7, ds), (2, gz), (5, gz), (8, dz)] {
            out[o..o + len].copy_from_slice(&t[k][e * len..(e + 1) * len]);
            o += len;
        }
        anyhow::ensure!(o == rec, "OV record layout: {o} bytes for {rec}");
        Ok(())
    })?;
    write_meta(path, &Meta { head, sums: sums.clone() })?;
    Ok(sums)
}
