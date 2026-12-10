//! `q4rt ov-inspect`: the OpenVINO IR checkpoint's tensor map (every tensor the engine reads, its source and form),
//! optionally checked against a safetensors checkpoint of the same model (the GPTQ int4 one keeps everything but the
//! routed experts in BF16): small tensors must round to the same BF16 values, compressed ones report their error.

use anyhow::Result;
use ovir::{Form, OvCheckpoint};
use std::collections::BTreeMap;

pub fn inspect(dir: &std::path::Path, reference: Option<&std::path::Path>) -> Result<()> {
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
