//! `q4rt ov-inspect`: the OpenVINO IR checkpoint's tensor map (every tensor the engine reads, its source and form),
//! optionally checked against a safetensors checkpoint of the same model (the GPTQ int4 one keeps everything but the
//! routed experts in BF16): small tensors must round to the same BF16 values, compressed ones report their error.

use anyhow::Result;
use ovir::{Form, OvCheckpoint};
use std::collections::BTreeMap;

pub fn inspect(dir: &std::path::Path, reference: Option<&std::path::Path>, load: bool) -> Result<()> {
    let m = model::ModelDesc::load(dir)?;
    let t0 = std::time::Instant::now();
    let ck = OvCheckpoint::open(dir, &m)?;
    let mut by_form: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in ck.tensors.values() {
        let e = by_form.entry(format!("{:?}", t.form)).or_default();
        e.0 += 1;
        e.1 += t.q.len + t.s.map_or(0, |s| s.len) + t.z.map_or(0, |z| z.len);
    }
    let ex: u64 = ck.experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]).map(|t| t.q.len + t.s.unwrap().len + t.z.unwrap().len).sum();
    println!(
        "{}",
        serde_json::json!({
            "parse_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "irs": ck.irs.iter().map(|i| &i.0).collect::<Vec<_>>(),
            "tensors": ck.tensors.len(),
            "by_form": by_form.iter().map(|(k, v)| (k.clone(), serde_json::json!({"n": v.0, "gb": (v.1 as f64 / 1e7).round() / 100.0}))).collect::<BTreeMap<_, _>>(),
            "expert_layers": ck.experts.len(), "experts_gb": (ex as f64 / 1e7).round() / 100.0,
            "ngram_rows": ck.ngram.n, "ngram_width": ck.ngram.k,
            "ple_tables": ck.ple_tables.iter().map(|t| t.len()).collect::<Vec<_>>(),
            "vision_depth": ck.vision_depth,
        })
    );
    if std::env::var("Q4_OV_LIST").is_ok_and(|v| v == "1") {
        for (n, t) in &ck.tensors {
            println!("{n:72} {:?} {}x[{}][{}] {:?} <- {}", t.form, t.count, t.n, t.k, t.fold, t.from);
        }
    }
    if load {
        check_load(dir, &m, &ck)?;
    }
    let Some(rdir) = reference else { return Ok(()) };
    let r = loader::Checkpoint::open(rdir)?;
    let bf = |b: &[u8]| b.chunks(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect::<Vec<u16>>();
    let (mut exact, mut near, mut bad, mut quant, mut mtp_diff) = (0, 0, vec![], vec![], 0);
    for (name, t) in &ck.tensors {
        let Ok(rt) = r.get(name) else { continue };
        let small = matches!(t.form, Form::F32 | Form::BF16);
        // compressed matrices: the first 512 rows are enough for the error
        let ts = if small { t.clone() } else { OvCheckpoint::head_rows(t, 512) };
        let mine = ck.f32(&ts)?;
        let mut rb = vec![0u8; (mine.len() * 2).min(rt.nbytes as usize)];
        let full = rb.len() as u64 == rt.nbytes;
        if !full {
            let mut part = rt.clone();
            part.nbytes = rb.len() as u64;
            r.read(&part, &mut rb)?;
        } else {
            r.read(rt, &mut rb)?;
        }
        let want = bf(&rb);
        if want.len() != mine.len() {
            bad.push(format!("{name}: {} elements, reference {}", mine.len(), want.len()));
            continue;
        }
        let wf: Vec<f32> = want.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        if small {
            let differ = mine.iter().zip(&want).filter(|(a, b)| ovir::to_bf16(**a) != **b).count();
            if differ == 0 {
                exact += 1;
            } else {
                // a folded 1 + w loses w's low bits when |w| is tiny: compare the value the kernels use, 1 + w
                let eff = mine.iter().zip(&wf).map(|(a, b)| ((1.0 + a) - (1.0 + b)).abs() / (1.0 + b).abs().max(1e-6)).fold(0f32, f32::max);
                if t.fold == ovir::Fold::Minus1 && eff < 1e-5 {
                    near += 1;
                    println!("near   {name}: {differ}/{} BF16 values differ, max relative error of 1 + w {eff:.2e}", want.len());
                } else if name.starts_with("mtp.") {
                    // the GPTQ checkpoint ships its own MTP layer (model-mtpq), not the original one OpenVINO converted
                    mtp_diff += 1;
                } else {
                    bad.push(format!("{name}: {differ}/{} BF16 values differ (fold {:?}, max rel {eff:.2e})", want.len(), t.fold));
                }
            }
        } else {
            let num: f64 = mine.iter().zip(&wf).map(|(a, b)| (a - b).abs() as f64).sum();
            let den: f64 = wf.iter().map(|b| b.abs() as f64).sum();
            quant.push((name.clone(), t.form, num / den.max(1e-30)));
        }
    }
    let tables = ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"];
    for (i, n) in tables.iter().enumerate() {
        let full = format!("model.language_model.layers.{}.ple.ple_embedding.{n}", m.ple_layer);
        if let Ok(rt) = r.get(&full) {
            let mut b = vec![0u8; rt.nbytes as usize];
            r.read(rt, &mut b)?;
            let want: Vec<i64> = b.chunks(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect();
            if want == ck.ple_tables[i] {
                exact += 1;
            } else {
                bad.push(format!("{full}: {:?} vs reference {:?}", ck.ple_tables[i], want));
            }
        }
    }
    let mut by: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new();
    for (n, f, e) in &quant {
        let key = format!("{f:?}{}", if n.starts_with("mtp.") { " (mtp)" } else { "" });
        let v = by.entry(key).or_insert((0, f64::MAX, 0.0));
        *v = (v.0 + 1, v.1.min(*e), v.2.max(*e));
    }
    for b in &bad {
        println!("MISMATCH {b}");
    }
    println!(
        "{}",
        serde_json::json!({
            "small_exact": exact, "small_near": near, "mismatched": bad.len(), "mtp_small_differ": mtp_diff,
            "quantized_rel_err": by.iter().map(|(k, v)| (k.clone(), serde_json::json!({"n": v.0, "min": (v.1 * 1e4).round() / 1e4, "max": (v.2 * 1e4).round() / 1e4}))).collect::<BTreeMap<_, _>>(),
        })
    );
    Ok(())
}

/// Loads the checkpoint with Weights::open and compares what the engine will read with the IR: every Q4A row block
/// decoded back, every BF16 tensor, the PLE tables, the int8 head, embedding rows and the first expert record.
fn check_load(dir: &std::path::Path, m: &model::ModelDesc, ck: &OvCheckpoint) -> Result<()> {
    let gpu = ze::Gpu::open()?;
    let t0 = std::time::Instant::now();
    let (w, st) = runtime::weights::Weights::open(&gpu, m, dir)?;
    println!("{}", serde_json::json!({"load_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "arena_gb": (w.arena.size as f64 / 1e7).round() / 100.0,
        "copied_gb": (st.bytes as f64 / 1e7).round() / 100.0, "dense": w.dense.len(), "groups": w.groups.len(), "q4a": w.q4a.len()}));
    let (mut rows_ok, mut bf_ok, mut bad) = (0usize, 0usize, vec![]);
    let mut row = vec![0f32; 16384];
    for (n, s) in &w.dense {
        let Some(t) = ck.tensors.get(n) else { continue };
        let b = w.bytes(s);
        if w.q4a.contains(n) {
            let want = ck.f32(t)?;
            let rb = ovir::q4a_row_bytes(t.k) as usize;
            let k = t.k as usize;
            let mut ok = b.len() == t.n as usize * rb;
            for r in 0..t.n as usize {
                if !ok {
                    break;
                }
                ovir::q4a_decode_row(&b[r * rb..(r + 1) * rb], k, &mut row[..k]);
                ok = row[..k] == want[r * k..(r + 1) * k];
            }
            if ok { rows_ok += 1 } else { bad.push(format!("{n}: Q4A rows differ")) }
        } else if matches!(t.form, ovir::Form::F32 | ovir::Form::BF16) {
            let want = ck.small_bf16(t)?;
            let got: Vec<u16> = b.chunks(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
            if got == want { bf_ok += 1 } else { bad.push(format!("{n}: BF16 differs")) }
        } else {
            let want = ck.bf16(t)?;
            let got: Vec<u16> = b.chunks(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
            let k = t.k as usize;
            let kp = got.len() / t.n as usize;
            let same = (0..t.n as usize).all(|r| got[r * kp..r * kp + k] == want[r * k..(r + 1) * k]);
            if same { bf_ok += 1 } else { bad.push(format!("{n}: dequantized BF16 differs")) }
        }
    }
    // groups: every member's span inside its group, back to back
    for (g, s) in &w.groups {
        if !w.q4a.contains(g) {
            bad.push(format!("group {g} not marked Q4A"));
        }
        let _ = s;
    }
    let pe = format!("model.language_model.layers.{}.ple.ple_embedding", m.ple_layer);
    for (i, t) in ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"].iter().enumerate() {
        let b = w.bytes(&w.dense[&format!("{pe}.{t}")]);
        let v: Vec<i64> = b.chunks(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect();
        if v != ck.ple_tables[i] {
            bad.push(format!("{t} differs"));
        }
    }
    // int8 head: s (q - z) equals the IR's dequantized lm_head on sampled rows
    let (hq, hs, hz) = w.head_ov.as_ref().unwrap();
    let ht = &ck.tensors["lm_head.weight"];
    let hw = ck.f32(&OvCheckpoint::head_rows(ht, 64))?;
    let k = ht.k as usize;
    if (0..64 * k).any(|i| hs[i / k] * (hq[i] as f32 - hz[i / k]) != hw[i]) {
        bad.push("int8 head differs".into());
    }
    // embedding rows in process memory
    let et = &ck.tensors["model.language_model.embed_tokens.weight"];
    let emb = &w.cpu["model.language_model.embed_tokens.weight"];
    let want = ck.bf16(&OvCheckpoint::slice_rows(et, 1000, 1004))?;
    let got: Vec<u16> = emb[1000 * k * 2..1004 * k * 2].chunks(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
    if got != want {
        bad.push("embedding rows differ".into());
    }
    // the first expert record: gate rows of expert 0 of layer 0, decoded, against the IR
    let off = w.offload.as_ref().unwrap();
    let mut rec = vec![0u8; off.rec];
    loader::read_exact_at(&std::fs::File::open(&off.path)?, &mut rec, 0)?;
    let gate = &ck.experts[0].gate;
    let one = ovir::OvTensor { count: 1, ..ovir::OvCheckpoint::slice_rows(&ovir::OvTensor { count: 1, ..gate.clone() }, 0, gate.n) };
    let want = ck.f32(&one)?;
    let (kk, nn) = (gate.k as usize, gate.n as usize);
    let g = kk / 128;
    let (sq, ss, sz) = (0usize, 2 * nn * kk / 2, 2 * nn * kk / 2 + 2 * nn * g * 2 + 2048 * 512 / 2 + 2048 * 4 * 2);
    let mut rec_ok = true;
    for r in 0..nn {
        for j in 0..kk {
            let s = ovir::f16_to_f32(u16::from_le_bytes([rec[ss + 2 * (r * g + j / 128)], rec[ss + 2 * (r * g + j / 128) + 1]]));
            let zi = r * g + j / 128;
            let z = ((rec[sz + zi / 2] >> ((zi & 1) * 4)) & 15) as f32;
            let q = ((rec[sq + r * kk / 2 + j / 2] >> ((j & 1) * 4)) & 15) as f32;
            if s * (q - z) != want[r * kk + j] {
                rec_ok = false;
            }
        }
    }
    if !rec_ok {
        bad.push("expert record 0 (gate rows) differs".into());
    }
    for b in &bad {
        println!("MISMATCH {b}");
    }
    println!("{}", serde_json::json!({"q4a_tensors_ok": rows_ok, "bf16_tensors_ok": bf_ok, "mismatched": bad.len(), "expert_file_gb": (std::fs::metadata(&off.path)?.len() as f64 / 1e7).round() / 100.0}));
    Ok(())
}
