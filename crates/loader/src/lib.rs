//! Checkpoint access. The manifest is `model.safetensors.index.json` when present, otherwise the headers of
//! every `model-*.safetensors` shard. Every header is validated (length bound, dtype x shape = byte span,
//! spans inside the file and not overlapping, no tensor defined twice) and any violation names the tensor.
//! Bytes are read with pread; `drop_cache` releases a shard's page cache after it has been copied to the
//! GPU, so loading 61 GB does not also fill 61 GB of page cache.

pub mod expect;

use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

/// Reads exactly `buf.len()` bytes at `off` (pread on unix, seek_read on Windows; neither moves a shared cursor
/// that matters here).
pub fn read_exact_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = f.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BF16,
    F16,
    F32,
    F8E4M3,
    U8,
    I32,
    I64,
}

impl DType {
    fn parse(s: &str) -> Result<DType> {
        Ok(match s {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            "F8_E4M3" => DType::F8E4M3,
            "U8" => DType::U8,
            "I32" => DType::I32,
            "I64" => DType::I64,
            other => bail!("unsupported dtype {other}"),
        })
    }
    pub fn size(self) -> u64 {
        match self {
            DType::BF16 | DType::F16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::F8E4M3 | DType::U8 => 1,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub shard: usize,
    /// Absolute byte offset in the shard file.
    pub offset: u64,
    pub nbytes: u64,
}

pub struct Checkpoint {
    pub dir: PathBuf,
    pub shards: Vec<PathBuf>,
    files: Vec<File>,
    pub tensors: HashMap<String, TensorInfo>,
}

const MAX_HEADER: u64 = 100 << 20;

fn read_header(path: &Path, shard: usize, file: &File, out: &mut HashMap<String, TensorInfo>) -> Result<()> {
    let flen = file.metadata()?.len();
    let mut lenb = [0u8; 8];
    read_exact_at(file, &mut lenb, 0).with_context(|| format!("{}: header length", path.display()))?;
    let hlen = u64::from_le_bytes(lenb);
    if hlen > MAX_HEADER || hlen.checked_add(8).is_none_or(|e| e > flen) {
        bail!("{}: header length {hlen} out of bounds (file {flen})", path.display());
    }
    let mut hb = vec![0u8; hlen as usize];
    read_exact_at(file, &mut hb, 8)?;
    let h: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&hb).with_context(|| format!("{}: header JSON", path.display()))?;
    let base = 8 + hlen;
    let mut spans: Vec<(u64, u64, String)> = vec![];
    for (name, v) in h {
        if name == "__metadata__" {
            continue;
        }
        let dtype = DType::parse(v["dtype"].as_str().unwrap_or("?")).with_context(|| name.clone())?;
        let shape: Vec<u64> = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
        let off = v["data_offsets"].as_array().context("data_offsets")?;
        let (b, e) = (off[0].as_u64().context("offset")?, off[1].as_u64().context("offset")?);
        let numel: u64 = shape.iter().product();
        if e < b || e - b != numel * dtype.size() {
            bail!("{name}: span {b}..{e} does not match {dtype:?} {shape:?}");
        }
        if base + e > flen {
            bail!("{name}: span ends at {} past the file end {flen}", base + e);
        }
        spans.push((b, e, name.clone()));
        let t = TensorInfo { name: name.clone(), dtype, shape, shard, offset: base + b, nbytes: e - b };
        if let Some(prev) = out.insert(name.clone(), t) {
            bail!("{name} defined twice ({} and {})", prev.shard, shard);
        }
    }
    spans.sort();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            bail!("{} overlaps {} in {}", w[1].2, w[0].2, path.display());
        }
    }
    Ok(())
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint> {
        let index = dir.join("model.safetensors.index.json");
        let mut shards: Vec<PathBuf> = if index.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
            let mut set: Vec<String> =
                v["weight_map"].as_object().context("weight_map")?.values().filter_map(|x| x.as_str().map(String::from)).collect();
            set.sort();
            set.dedup();
            set.into_iter().map(|f| dir.join(f)).collect()
        } else {
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p.file_name().unwrap().to_string_lossy();
                    n.starts_with("model-") && n.ends_with(".safetensors")
                })
                .collect();
            v.sort();
            v
        };
        shards.sort();
        let mut files = vec![];
        let mut tensors = HashMap::new();
        for (i, p) in shards.iter().enumerate() {
            let f = File::open(p).with_context(|| format!("open {}", p.display()))?;
            read_header(p, i, &f, &mut tensors)?;
            files.push(f);
        }
        Ok(Checkpoint { dir: dir.to_path_buf(), shards, files, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not in checkpoint"))
    }

    /// Reads a tensor's bytes into `dst` (exactly `nbytes` long).
    pub fn read(&self, t: &TensorInfo, dst: &mut [u8]) -> Result<()> {
        if dst.len() as u64 != t.nbytes {
            bail!("{}: destination {} bytes, tensor {}", t.name, dst.len(), t.nbytes);
        }
        read_exact_at(&self.files[t.shard], dst, t.offset).with_context(|| format!("read {}", t.name))
    }

    /// Drops the page cache of one shard (after its bytes are on the GPU).
    /// Drops the page cache of one tensor's bytes (the rest of its file, e.g. a mapped table, stays cached).
    #[cfg_attr(not(unix), allow(unused_variables))]
    pub fn drop_range(&self, t: &TensorInfo) {
        // Windows: no page-cache hint; the offload loader reads unbuffered instead
        #[cfg(unix)]
        unsafe { libc::posix_fadvise(self.files[t.shard].as_raw_fd(), t.offset as libc::off_t, t.nbytes as libc::off_t, libc::POSIX_FADV_DONTNEED) };
    }

    #[cfg_attr(not(unix), allow(unused_variables))]
    pub fn drop_cache(&self, shard: usize) {
        #[cfg(unix)]
        unsafe { libc::posix_fadvise(self.files[shard].as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }

    pub fn total_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.nbytes).sum()
    }

    /// Bytes per dtype.
    pub fn bytes_by_dtype(&self) -> BTreeMap<String, u64> {
        let mut m = BTreeMap::new();
        for t in self.tensors.values() {
            *m.entry(format!("{:?}", t.dtype)).or_insert(0) += t.nbytes;
        }
        m
    }
}
