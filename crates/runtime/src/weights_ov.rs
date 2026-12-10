//! Weights of an OpenVINO IR export (`OpenVINO/Qwen4-35B-A3B-int4-ov`, located by the `ovir` crate) in the same
//! [`Weights`] the safetensors loader builds, so the engine runs it unchanged apart from the kernel builds:
//!   dense int4 matrices (Q4A) as row blocks ([`ovir::q4a_row_bytes`]), grouped like the BF16 ones (gdn_in, attn_in,
//!     moe_in, down_inject) so one GEMV still covers a group;
//!   small tensors as BF16 (folded forms undone: 1 + w -> w, exp(A_log) -> A_log);
//!   int8 conv1d weights, the MTP mixer's int8 up matrix and the int8 vision tower dequantized to BF16 (user decision:
//!     no int8 kernels for them);
//!   routed experts in the expert file ([`crate::offload::expert_file_ov`]): this checkpoint needs Q4_OFFLOAD=1
//!     (Q4_EXPERT_GPU_RATIO=1 keeps all of them on the GPU);
//!   the token embedding dequantized to BF16 in process memory (the offload's CPU embedding path), the lm_head as the
//!     engine's int8 head with a zero point per row, the PLE n-gram table read from the IR file row by row.

use super::*;
use std::collections::HashSet;

enum Job {
    /// Q4A row blocks of a tensor
    Rows(String),
    /// a small tensor as BF16
    Small(String),
    /// an int8 matrix dequantized to BF16, rows padded to `kp` columns (zeros)
    Deq(String, u64),
    /// one of the three PLE tables, i64
    I64(usize),
}

pub(super) fn load_ov<'g>(gpu: &'g Gpu, m: &ModelDesc, dir: &std::path::Path) -> Result<(Weights<'g>, LoadStats)> {
    if !std::env::var("Q4_OFFLOAD").is_ok_and(|v| v == "1") {
        bail!("{}: OpenVINO checkpoints run with the MoE offload; set Q4_OFFLOAD=1 (Q4_EXPERT_GPU_RATIO=1 keeps every expert on the GPU)", dir.display());
    }
    let t_open = Instant::now();
    let ck = ovir::OvCheckpoint::open(dir, m)?;
    let c = &m.cfg;
    let lm = "model.language_model";
    let vision = std::env::var("Q4_VISION").is_ok_and(|v| v == "1");
    let has_mtp = std::env::var("Q4_MTP").map_or(true, |v| v != "0") && ck.tensors.contains_key("mtp.fc_embedding.weight");
    let embed = format!("{lm}.embed_tokens.weight");
    let keep = |n: &str| (vision || !n.starts_with("model.visual")) && (has_mtp || !n.starts_with("mtp.")) && n != "lm_head.weight" && n != embed;
    let get = |n: &str| ck.tensors.get(n).with_context(|| format!("OV checkpoint: {n}"));

    let mut plan = Plan { next: 0, copies: vec![] };
    let mut jobs: Vec<(u64, Job)> = vec![];
    let mut dense = HashMap::new();
    let mut groups = HashMap::new();
    let mut q4a = HashSet::new();

    // row groups, as in Weights::load: one Q4A block of every member's rows (all members share K)
    let mut layer_list: Vec<(String, model::LayerKind)> = m.layers.iter().enumerate().map(|(l, k)| (format!("{lm}.layers.{l}"), *k)).collect();
    if has_mtp {
        layer_list.push(("mtp.layers.0".to_string(), model::LayerKind::Attn));
    }
    for (p, kind) in &layer_list {
        let mut gs: Vec<(String, Vec<String>)> = vec![];
        match kind {
            model::LayerKind::Gdn => gs.push((format!("{p}.gdn_in"), ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].iter().map(|x| format!("{p}.linear_attn.{x}.weight")).collect())),
            model::LayerKind::Attn => gs.push((format!("{p}.attn_in"), ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"].iter().map(|x| format!("{p}.self_attn.{x}.weight")).collect())),
        }
        gs.push((format!("{p}.moe_in"), ["gate", "shared_expert_gate", "shared_expert.gate_proj", "shared_expert.up_proj"].iter().map(|x| format!("{p}.mlp.{x}.weight")).collect()));
        for b in ["attn_hyper_connection", "mlp_hyper_connection"] {
            gs.push((format!("{p}.{b}.down_inject"), vec![format!("{p}.{b}.input_mix_weight_down.weight"), format!("{p}.{b}.block_inject_weight.weight")]));
        }
        for (gname, members) in gs {
            let k = get(&members[0])?.k;
            let rb = ovir::q4a_row_bytes(k);
            let mut total = 0;
            for n in &members {
                let t = get(n)?;
                if t.form != ovir::Form::Q4A || t.k != k {
                    bail!("{gname}: member {n} is {:?} [{}][{}], the group needs Q4A with K = {k}", t.form, t.n, t.k);
                }
                total += t.n * rb;
            }
            let span = plan.reserve(total);
            let mut at = span.offset;
            for n in &members {
                let bytes = get(n)?.n * rb;
                jobs.push((at, Job::Rows(n.clone())));
                dense.insert(n.clone(), Span { offset: at, bytes });
                q4a.insert(n.clone());
                at += bytes;
            }
            q4a.insert(gname.clone());
            groups.insert(gname, span);
        }
    }
    // everything else the engine reads
    for (n, t) in &ck.tensors {
        if !keep(n) || dense.contains_key(n) {
            continue;
        }
        match t.form {
            ovir::Form::Q4A => {
                let s = plan.reserve(t.n * ovir::q4a_row_bytes(t.k));
                jobs.push((s.offset, Job::Rows(n.clone())));
                dense.insert(n.clone(), s);
                q4a.insert(n.clone());
            }
            ovir::Form::F32 | ovir::Form::BF16 => {
                let s = plan.reserve(t.k * 2);
                jobs.push((s.offset, Job::Small(n.clone())));
                dense.insert(n.clone(), s);
            }
            ovir::Form::U8A | ovir::Form::I8S => {
                // vision MLP fc2 [1152][4304]: rows padded to K = 4320 for the DPAS GEMM's 32-k step (as Weights::load)
                let kp = if n.starts_with("model.visual.blocks.") && n.ends_with(".mlp.linear_fc2.weight") { t.k.div_ceil(32) * 32 } else { t.k };
                let s = plan.reserve(t.n * kp * 2);
                jobs.push((s.offset, Job::Deq(n.clone(), kp)));
                dense.insert(n.clone(), s);
            }
        }
    }
    for (i, t) in ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"].iter().enumerate() {
        let s = plan.reserve(ck.ple_tables[i].len() as u64 * 8);
        jobs.push((s.offset, Job::I64(i)));
        dense.insert(format!("{lm}.layers.{}.ple.ple_embedding.{t}", m.ple_layer), s);
    }

    // routed experts: the expert file (the MTP layer's too, loaded or not)
    let (ne, mi, h) = (c.num_experts as usize, c.moe_intermediate_size as usize, c.hidden_size as usize);
    let layers: Vec<usize> = (0..ck.experts.len()).collect();
    let path = std::env::var("Q4_EXPERT_FILE").map_or_else(|_| dir.join("q4rt_experts_ov_int4.bin"), std::path::PathBuf::from);
    let sums = crate::offload::expert_file_ov(&ck, &path, &layers, ne, h, mi)?;
    let offload = Some(crate::offload::OffloadSrc {
        path,
        nl: layers.len(),
        nt: m.layers.len(),
        ne,
        group: 128,
        rec: crate::offload::rec_bytes_asym(h, mi),
        sums: std::sync::Arc::new(sums),
        asym: true,
    });
    let none = Span { offset: 0, bytes: 0 };
    let experts = (0..m.layers.len() + has_mtp as usize)
        .map(|_| ExpertLayer { fmt: ExpertFmt::Gptq4 { group: 128 }, gate_up: none, gate_up_scale: none, down: none, down_scale: none })
        .collect();

    // the PLE n-gram table stays in the IR file: rows of 128 int8 + one f16 scale, read per step
    let ng = &ck.ngram;
    let bin = ck.irs[ng.q.ir].1.bin.clone();
    let (qs, ss) = (ng.q, ng.s.context("n-gram scales")?);
    let ple_map = Some(ple_map_ov(&bin, ng.n, qs.off, ss.off, qs.len, ss.len)?);

    // process memory: the embedding as BF16 rows (the offload's CPU embedding path), BF16 routers for the prediction
    let mut cpu = HashMap::new();
    let et = get(&embed)?;
    let mut emb = Vec::with_capacity((et.n * et.k * 2) as usize);
    let step = 8192;
    for r0 in (0..et.n).step_by(step as usize) {
        let part = ovir::OvCheckpoint::slice_rows(et, r0, (r0 + step).min(et.n));
        for v in ck.bf16(&part)? {
            emb.extend_from_slice(&v.to_le_bytes());
        }
    }
    cpu.insert(embed.clone(), emb);
    let mut routers_bf16 = vec![];
    for (p, _) in &layer_list {
        routers_bf16.push(ck.bf16(get(&format!("{p}.mlp.gate.weight"))?)?);
    }
    let head_ov = Some(ck.head_i8(get("lm_head.weight")?)?);
    eprintln!("OpenVINO checkpoint mapped in {:.1} s ({} tensors, {} Q4A)", t_open.elapsed().as_secs_f64(), dense.len(), q4a.len());

    let total = plan.next;
    wait_for_memory(total)?;
    let t0 = Instant::now();
    let mut arena = gpu.alloc(MemKind::Host, total as usize, 1 << 21).context("weights arena")?;
    let base = arena.as_slice_mut::<u8>();
    let mut bytes = 0u64;
    for (at, job) in &jobs {
        let at = *at as usize;
        match job {
            Job::Rows(n) => {
                let t = get(n)?;
                let len = (t.n * ovir::q4a_row_bytes(t.k)) as usize;
                ck.write_q4a_rows(t, &mut base[at..at + len])?;
                bytes += len as u64;
            }
            Job::Small(n) => {
                let v = ck.small_bf16(get(n)?)?;
                for (i, x) in v.iter().enumerate() {
                    base[at + 2 * i..at + 2 * i + 2].copy_from_slice(&x.to_le_bytes());
                }
                bytes += 2 * v.len() as u64;
            }
            Job::Deq(n, kp) => {
                let t = get(n)?;
                let v = ck.bf16(t)?;
                let (k, kp) = (t.k as usize, *kp as usize);
                base[at..at + t.n as usize * kp * 2].fill(0);
                for (i, x) in v.iter().enumerate() {
                    let o = at + 2 * ((i / k) * kp + i % k);
                    base[o..o + 2].copy_from_slice(&x.to_le_bytes());
                }
                bytes += 2 * v.len() as u64;
            }
            Job::I64(i) => {
                for (j, x) in ck.ple_tables[*i].iter().enumerate() {
                    base[at + 8 * j..at + 8 * j + 8].copy_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    let stats = LoadStats { bytes, seconds: t0.elapsed().as_secs_f64() };
    Ok((
        Weights {
            arena,
            dense,
            groups,
            experts,
            ngram: Span { offset: 0, bytes: 0 },
            ngram_scale: Span { offset: 0, bytes: 0 },
            ngram_rows: ng.n,
            ngram_bf16: false,
            ple_map,
            offload,
            cpu,
            q4a,
            ngram_i8: true,
            head_ov,
            routers_bf16,
        },
        stats,
    ))
}

/// The PLE map over one IR file: `rows` rows of 128 int8 at `q_off`, one f16 scale per row at `s_off`.
fn ple_map_ov(bin: &std::path::Path, rows: u64, q_off: u64, s_off: u64, q_len: u64, s_len: u64) -> Result<PleMap> {
    let ranges = vec![(bin.to_path_buf(), q_off, q_len), (bin.to_path_buf(), s_off, s_len)];
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(bin)?;
        let len = f.metadata()?.len() as usize;
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        anyhow::ensure!(p != libc::MAP_FAILED, "mmap {}", bin.display());
        unsafe { libc::madvise(p, len, libc::MADV_RANDOM) };
        let b = p as *const u8;
        return Ok(PleMap {
            rows_per: rows,
            row_bytes: 128,
            scale_bytes: 2,
            data: vec![unsafe { b.add(q_off as usize) }],
            scale: vec![unsafe { b.add(s_off as usize) }],
            maps: vec![(p, len)],
            ranges,
        });
    }
    #[cfg(not(unix))]
    {
        let files = vec![(0..PLE_READERS).map(|_| crate::offload::open_unbuffered(bin)).collect::<Result<Vec<_>>>()?];
        Ok(PleMap { rows_per: rows, row_bytes: 128, scale_bytes: 2, data: vec![], scale: vec![], maps: vec![], ranges, rd: vec![(0, q_off, s_off)], files, pool: Default::default() })
    }
}
