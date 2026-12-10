mod probe;
mod probe2;
mod ov;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "q4rt", about = "Qwen4-35B-A3B inference engine for the PTL iGPU")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Image chat check (P7): one user turn with an image and a question, greedy reply (prefill_media + steps).
    VisionChat {
        model: std::path::PathBuf,
        image: std::path::PathBuf,
        question: String,
        #[arg(long, default_value_t = 128)]
        n: usize,
        #[arg(long)]
        split: bool,
        /// Print the prompt ids and the reply ids (for the transformers check).
        #[arg(long)]
        ids: bool,
        /// Enable the MTP layer (its rows run over the prompt as in the server).
        #[arg(long)]
        mtp: bool,
    },
    /// Vision tower check (P7): runs the GPU tower on an image and writes embed0 / block0 / embeds (f32) to <out_dir>.
    VisionRun {
        model: std::path::PathBuf,
        image: std::path::PathBuf,
        out_dir: std::path::PathBuf,
    },
    /// Vision preprocessing check (P7): writes the image's patches (f32, n x 1536) and grid to <out>.
    VisionPrep {
        image: std::path::PathBuf,
        out: std::path::PathBuf,
        #[arg(long, default_value_t = 65536)]
        min_pixels: usize,
        #[arg(long, default_value_t = 16777216)]
        max_pixels: usize,
    },
    /// OpenAI-compatible server (plan P5): /v1/chat/completions (+SSE), /v1/models, /health, /tokenize.
    Serve {
        model: std::path::PathBuf,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// context positions per slot (default 65536; 131072 with the MoE offload, Q4_OFFLOAD=1, whose KV is 8-bit)
        #[arg(long)]
        max_ctx: Option<usize>,
        /// prefill chunk (tokens)
        #[arg(long, default_value_t = 2048)]
        prefill: usize,
        /// MTP drafts per verify step for greedy requests (0 = off)
        #[arg(long, default_value_t = 2)]
        mtp: usize,
        /// CPU+GPU split (decode defaults)
        #[arg(long)]
        split: bool,
        #[arg(long, default_value = "qwen4-35b-a3b")]
        served_name: String,
        /// sequence slots (continuous batching, up to 8; 1 = one request at a time)
        #[arg(long, default_value_t = 1)]
        slots: usize,
        /// KV pool for the slots in GB (0: 8 for checkpoints over 64 GB, else 12)
        #[arg(long, default_value_t = 0.0)]
        kv_pool_gb: f64,
        /// temperature for requests that set none (0 = greedy: MTP drafts; e.g. agent clients that omit it);
        /// default 1.0, 0 with the MoE offload (Q4_OFFLOAD=1)
        #[arg(long)]
        default_temperature: Option<f64>,
    },
    /// Hardware probes (plan P0). Prints a JSON record per probe.
    Probe {
        /// info | gap | bw | fence | alloc | all
        which: String,
        /// Size of the large allocation for `alloc`, in GiB.
        #[arg(long, default_value_t = 21.0)]
        alloc_gib: f64,
        /// Data for `bw-data`: "random" or "<file>@<byte offset>".
        #[arg(long, default_value = "random")]
        src: String,
    },
    /// Validate a checkpoint against the model description (plan P1 loader gate).
    Inspect {
        /// Model directory (config.json + safetensors shards).
        model: std::path::PathBuf,
    },
    /// OpenVINO IR checkpoint map: every tensor the engine reads, its IR source and storage form; with
    /// --reference <safetensors dir>, small tensors are checked for equal BF16 values and quantized ones for error.
    OvInspect {
        model: std::path::PathBuf,
        #[arg(long)]
        reference: Option<std::path::PathBuf>,
        /// Also load the weights (Weights::open, Q4_OFFLOAD=1: writes the expert file once) and check the arena.
        #[arg(long)]
        load: bool,
    },
    /// Tokenizer parity helper: encodes a JSON list of strings, prints a JSON list of id lists and the
    /// streamed detokenization of each (tools/oracle/tok_parity.py compares them with Qwen4Tokenizer).
    TokEncode {
        model: std::path::PathBuf,
        corpus: std::path::PathBuf,
        #[arg(long)]
        allow_special: bool,
    },
    /// Chat-encoder parity helper: encodes a JSON list of {messages, tools, opts} cases and prints
    /// {ok, text, ids} or {err} per case (tools/oracle/chat_parity.py compares with encoding_qwen4.py).
    ChatEncode {
        model: std::path::PathBuf,
        cases: std::path::PathBuf,
    },
    /// Response-parser parity helper: parses a JSON list of {ids, tools} assistant bodies.
    ParseResponse {
        model: std::path::PathBuf,
        cases: std::path::PathBuf,
    },
    /// Load all weights into GPU-visible memory; report time and verify sampled tensors against the files.
    Load { model: std::path::PathBuf },
    /// Eager GPU decode (plan P1.5/P2). With --golden: teacher-forced comparison with an oracle record;
    /// with --prompt: free greedy generation.
    Decode {
        model: std::path::PathBuf,
        #[arg(long)]
        golden: Vec<std::path::PathBuf>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 32)]
        n: usize,
        #[arg(long, default_value_t = 8192)]
        max_ctx: usize,
        /// Per-kernel GPU time of the generated steps (eager walk, timestamp event per launch).
        #[arg(long)]
        profile: bool,
        /// CPU+GPU split (plan 4.5): the CPU computes the last --split-head fraction of the head rows.
        #[arg(long)]
        split: bool,
        #[arg(long, default_value_t = 0.35)]
        split_head: f64,
        #[arg(long, default_value_t = 11)]
        split_threads: usize,
        /// CPU fraction of the per-layer GDN / attention input projection rows (0 = not split).
        #[arg(long, default_value_t = 0.45)]
        split_gdn: f64,
        /// Read the prompt text from a file (long prompts exceed the argument limit).
        #[arg(long)]
        prompt_file: Option<std::path::PathBuf>,
        /// MTP acceptance measurement (P8): after every target step an MTP draft for the token after next.
        #[arg(long)]
        mtp_measure: bool,
        /// Speculative decoding with k MTP drafts per verify step (P8; 0 = off).
        #[arg(long, default_value_t = 0)]
        mtp: usize,
        /// Chunked prefill of the prompt (P4), chunk size in tokens (0 = token by token).
        #[arg(long, default_value_t = 0)]
        prefill: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Probe { which, alloc_gib, src } => {
            if which == "bw-data" {
                probe::bw_data(&src)
            } else if which == "dio" {
                probe2::dio(&ze::Gpu::open()?, &src)
            } else {
                probe::run(&which, alloc_gib)
            }
        }
        Cmd::Inspect { model } => inspect(&model),
        Cmd::OvInspect { model, reference, load } => ov::inspect(&model, reference.as_deref(), load),
        Cmd::TokEncode { model, corpus, allow_special } => tok_encode(&model, &corpus, allow_special),
        Cmd::ChatEncode { model, cases } => chat_encode(&model, &cases),
        Cmd::ParseResponse { model, cases } => parse_response(&model, &cases),
        Cmd::Load { model } => load(&model),
        Cmd::VisionChat { model, image, question, n, split, ids: show_ids, mtp } => {
            let m = model::ModelDesc::load(&model)?;
            let gpu = ze::Gpu::open()?;
            let (w, _) = runtime::weights::Weights::open(&gpu, &m, &model)?;
            let mut eng = runtime::engine::Engine::new(&gpu, m, w, 32768)?;
            if split {
                eng.enable_split(0.35, 11, 0.45)?;
            }
            eng.enable_prefill(2048)?;
            if mtp {
                eng.enable_mtp()?;
            }
            eng.enable_vision(4096)?;
            let tok = tokenizer::Tokenizer::load(&model)?;
            let img = vision::preprocess(&std::fs::read(&image)?, 65536, 1 << 20)?;
            let msgs = serde_json::json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": question}]}]);
            let opts = tokenizer::chat::EncodeOpts { add_generation_prompt: true, enable_thinking: Some(false), reasoning_effort: None, preserve_thinking: None };
            let segs = tokenizer::chat::encode(msgs.as_array().unwrap(), None, &opts).map_err(anyhow::Error::msg)?;
            let base = tokenizer::chat::to_ids(&tok, &segs);
            let mut ids = vec![];
            let mut start = 0;
            for &t in &base {
                if t == tokenizer::IMAGE_PAD {
                    start = ids.len();
                    ids.extend(std::iter::repeat_n(t, img.n_tokens()));
                } else {
                    ids.push(t);
                }
            }
            let t0 = std::time::Instant::now();
            let (mut next, _, _) = eng.prefill_media(&ids, None, &[(start, img)])?;
            let ttft = t0.elapsed().as_secs_f64();
            let mut out = vec![next];
            while out.len() < n && next != tokenizer::IM_END {
                next = eng.step(next)?;
                out.push(next);
            }
            println!("{}", tok.decode(&out));
            if show_ids {
                println!("{}", serde_json::json!({"prompt": ids, "reply": out}));
            }
            eprintln!("prompt {} tokens (image at {start}), TTFT {ttft:.2} s, {} tokens", ids.len(), out.len());
            Ok(())
        }
        Cmd::VisionRun { model, image, out_dir } => {
            let m = model::ModelDesc::load(&model)?;
            let gpu = ze::Gpu::open()?;
            let (w, _) = runtime::weights::Weights::open(&gpu, &m, &model)?;
            let hidden = m.cfg.hidden_size as usize;
            let mut eng = runtime::engine::Engine::new(&gpu, m, w, 4096)?;
            eng.enable_prefill(256)?;
            eng.enable_vision(16384)?;
            let im = vision::preprocess(&std::fs::read(&image)?, 65536, 16777216)?;
            let t0 = std::time::Instant::now();
            let (e0, b0) = eng.vision_encode(&im, true)?.unwrap();
            let t1 = std::time::Instant::now();
            eng.vision_encode(&im, false)?;
            let dt = t1.elapsed().as_secs_f64();
            let emb: Vec<f32> = eng.vision_embeddings(im.n_tokens()).iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            std::fs::create_dir_all(&out_dir)?;
            let put = |n: &str, v: &[f32]| std::fs::write(out_dir.join(n), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            put("embed0.f32", &e0)?;
            put("block0.f32", &b0)?;
            put("embeds.f32", &emb)?;
            println!("{}", serde_json::json!({"grid_thw": im.grid, "tokens": im.n_tokens(), "hidden": hidden, "first_s": (t1 - t0).as_secs_f64(), "encode_s": dt}));
            Ok(())
        }
        Cmd::VisionPrep { image, out, min_pixels, max_pixels } => {
            let im = vision::preprocess(&std::fs::read(&image)?, min_pixels, max_pixels)?;
            let bytes: Vec<u8> = im.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&out, bytes)?;
            println!("{}", serde_json::json!({"grid_thw": im.grid, "patches": im.n_patches(), "tokens": im.n_tokens()}));
            Ok(())
        }
        Cmd::Serve { model, host, port, max_ctx, prefill, mtp, split, served_name, slots, kv_pool_gb, default_temperature } => {
            // the MoE offload's defaults: 128K context (8-bit KV), greedy unless the request says otherwise
            let offload = std::env::var("Q4_OFFLOAD").is_ok_and(|v| v == "1");
            server::serve(server::ServeOpts {
                model, host, port, max_ctx: max_ctx.unwrap_or(if offload { 131072 } else { 65536 }),
                prefill, mtp, split: split.then_some((0.35, 11, 0.45)), served_name, slots: slots.clamp(1, 8), kv_pool_gb,
                default_temperature: default_temperature.unwrap_or(if offload { 0.0 } else { 1.0 }),
            })
        }
        Cmd::Decode { model, golden, prompt, prompt_file, n, max_ctx, profile, split, split_head, split_threads, split_gdn, prefill, mtp_measure, mtp } => decode(&model, &golden, match prompt_file {
            Some(f) => Some(std::fs::read_to_string(f)?),
            None => prompt,
        }, mtp_measure, mtp, n, max_ctx, profile, split.then_some((split_head, split_threads, split_gdn)), prefill),
    }
}

fn inspect(dir: &std::path::Path) -> Result<()> {
    let m = model::ModelDesc::load(dir)?;
    let ck = loader::Checkpoint::open(dir)?;
    let r = loader::expect::check(&m, &ck);
    let gib = |b: u64| (b as f64 / 1e9 * 100.0).round() / 100.0;
    println!(
        "{}",
        serde_json::json!({
            "layers": m.layers.len(), "gdn": m.n_gdn(), "attn": m.n_attn(), "ple_layer_0based": m.ple_layer,
            "shards": ck.shards.len(), "tensors": ck.tensors.len(), "total_gb": gib(ck.total_bytes()),
            "gb_by_dtype": ck.bytes_by_dtype().into_iter().map(|(k, v)| (k, gib(v))).collect::<std::collections::BTreeMap<_, _>>(),
            "expected": r.expected, "missing": r.missing.len(), "mismatched": r.mismatched.len(),
            "unexpected": r.unexpected.len(), "mtp_or_vision": r.ignored_mtp_vision,
        })
    );
    for (what, v) in [("MISSING", &r.missing), ("MISMATCH", &r.mismatched), ("UNEXPECTED", &r.unexpected)] {
        for x in v.iter().take(8) {
            println!("{what} {x}");
        }
        if v.len() > 8 {
            println!("{what} ... {} more", v.len() - 8);
        }
    }
    Ok(())
}

fn tok_encode(dir: &std::path::Path, corpus: &std::path::Path, allow_special: bool) -> Result<()> {
    let tok = tokenizer::Tokenizer::load(dir)?;
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(corpus)?)?;
    let t0 = std::time::Instant::now();
    let ids: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode_segment(t, allow_special)).collect();
    let enc_s = t0.elapsed().as_secs_f64();
    let streamed: Vec<String> = ids
        .iter()
        .map(|v| {
            let mut d = tokenizer::Detok::default();
            let mut s: String = v.iter().map(|&i| d.push(&tok, i)).collect();
            s.push_str(&d.finish());
            s
        })
        .collect();
    let n: usize = ids.iter().map(|v| v.len()).sum();
    eprintln!("encoded {} texts, {} tokens in {:.3} s", texts.len(), n, enc_s);
    println!("{}", serde_json::json!({"ids": ids, "streamed": streamed}));
    Ok(())
}

fn chat_encode(dir: &std::path::Path, cases: &std::path::Path) -> Result<()> {
    use tokenizer::chat;
    let tok = tokenizer::Tokenizer::load(dir)?;
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(cases)?)?;
    let mut out = vec![];
    for c in &cases {
        let msgs = c["messages"].as_array().cloned().unwrap_or_default();
        let tools = c.get("tools").and_then(|t| t.as_array()).cloned();
        let o = &c["opts"];
        let opts = chat::EncodeOpts {
            add_generation_prompt: o["add_generation_prompt"].as_bool().unwrap_or(false),
            enable_thinking: o["enable_thinking"].as_bool(),
            reasoning_effort: o["reasoning_effort"].as_str().map(String::from),
            preserve_thinking: o["preserve_thinking"].as_bool(),
        };
        out.push(match chat::encode(&msgs, tools.as_deref(), &opts) {
            Ok(segs) => serde_json::json!({"ok": true, "text": chat::render_string(&segs), "ids": chat::to_ids(&tok, &segs)}),
            Err(e) => serde_json::json!({"ok": false, "err": e}),
        });
    }
    println!("{}", serde_json::Value::Array(out));
    Ok(())
}

fn parse_response(dir: &std::path::Path, cases: &std::path::Path) -> Result<()> {
    let tok = tokenizer::Tokenizer::load(dir)?;
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(cases)?)?;
    let mut out = vec![];
    for c in &cases {
        let ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let tools = c["tools"].as_array().cloned().unwrap_or_default();
        out.push(match tokenizer::response::parse_ids(&tok, &ids, &tools) {
            Ok(p) => serde_json::json!({
                "ok": true, "reasoning": p.reasoning, "content": p.content,
                "calls": p.tool_calls.iter().map(|t| serde_json::json!({"name": t.name, "arguments": t.arguments_json()})).collect::<Vec<_>>(),
            }),
            Err(e) => serde_json::json!({"ok": false, "err": e}),
        });
    }
    println!("{}", serde_json::Value::Array(out));
    Ok(())
}

fn load(dir: &std::path::Path) -> Result<()> {
    let m = model::ModelDesc::load(dir)?;
    let ck = loader::Checkpoint::open(dir)?;
    let gpu = ze::Gpu::open()?;
    let (w, st) = runtime::weights::Weights::load(&gpu, &m, &ck)?;
    // Verify: a few dense tensors, experts of the first and last layer, n-gram shards 0 and 127.
    let mut checked = 0;
    let mut check = |span: &runtime::weights::Span, name: &str| -> Result<()> {
        let t = ck.get(name)?;
        let mut buf = vec![0u8; t.nbytes as usize];
        ck.read(t, &mut buf)?;
        anyhow::ensure!(&w.bytes(span)[..buf.len()] == buf.as_slice(), "{name}: bytes differ");
        checked += 1;
        Ok(())
    };
    for n in ["lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.layers.39.linear_attn.in_proj_qkv.weight"] {
        if let Some(s) = w.dense.get(n) { check(&s.clone(), n)?; }
    }
    let lm = "model.language_model";
    for (l, e) in [(0usize, 0u64), (39, 255)] {
        let x = w.experts[l];
        let gu = runtime::weights::Span { offset: x.gate_up.offset + e * 2 * 512 * 2048, bytes: 512 * 2048 };
        check(&gu, &format!("{lm}.layers.{l}.mlp.experts.{e}.gate_proj.weight"))?;
        let up = runtime::weights::Span { offset: gu.offset + 512 * 2048, bytes: 512 * 2048 };
        check(&up, &format!("{lm}.layers.{l}.mlp.experts.{e}.up_proj.weight"))?;
        let dn = runtime::weights::Span { offset: x.down.offset + e * 2048 * 512, bytes: 2048 * 512 };
        check(&dn, &format!("{lm}.layers.{l}.mlp.experts.{e}.down_proj.weight"))?;
        let ds = runtime::weights::Span { offset: x.down_scale.offset + e * 2048 * 16, bytes: 2048 * 16 };
        check(&ds, &format!("{lm}.layers.{l}.mlp.experts.{e}.down_proj.weight_scale"))?;
    }
    let rows = w.ngram_rows / 128;
    for s in [0u64, 127] {
        let sp = runtime::weights::Span { offset: w.ngram.offset + s * rows * 128, bytes: rows * 128 };
        check(&sp, &format!("{lm}.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"))?;
    }
    println!(
        "{}",
        serde_json::json!({"loaded_gb": st.bytes as f64 / 1e9, "arena_gb": w.arena.size as f64 / 1e9, "seconds": st.seconds,
                           "gb_per_s": st.bytes as f64 / 1e9 / st.seconds, "dense_tensors": w.dense.len(),
                           "expert_layers": w.experts.len(), "ngram_rows": w.ngram_rows, "verified_tensors": checked})
    );
    Ok(())
}

fn decode(dir: &std::path::Path, golden: &[std::path::PathBuf], prompt: Option<String>, mtp_measure: bool, mtp_k: usize, n: usize, max_ctx: usize, profile: bool, split: Option<(f64, usize, f64)>, prefill: usize) -> Result<()> {
    let m = model::ModelDesc::load(dir)?;
    let gpu = ze::Gpu::open()?;
    let (w, st) = runtime::weights::Weights::open(&gpu, &m, dir)?;
    eprintln!("weights: {:.1} GB in {:.1} s", st.bytes as f64 / 1e9, st.seconds);
    let tok = tokenizer::Tokenizer::load(dir)?;
    // Q4_SEQS / Q4_SEQ (test aid): an engine with that many sequence slots, decoding in slot Q4_SEQ
    let nseq: usize = std::env::var("Q4_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut eng = runtime::engine::Engine::new_seqs(&gpu, m, w, max_ctx, nseq)?;
    if let Some(s) = std::env::var("Q4_SEQ").ok().and_then(|v| v.parse::<usize>().ok()) {
        eng.select_seq(s)?;
        eng.reset()?;
    }
    if let Some((frac, threads, gdn)) = split.or_else(|| std::env::var("Q4_SPLIT").ok().filter(|v| v == "1").map(|_| (0.35, 11, 0.45))) {
        eng.enable_split(frac, threads, gdn)?;
        eprintln!("CPU+GPU split on: head CPU fraction {frac}, GDN-in CPU fraction {gdn}, {threads} worker threads + caller");
    }
    if prefill > 0 {
        eng.enable_prefill(prefill)?;
        eprintln!("chunked prefill on: {prefill} tokens per chunk");
    }
    if let Ok(file) = std::env::var("Q4_BATCH_TEST") {
        // continuous-batching test: prompt i (line i of the file) prefilled into sequence slot i, then batch steps
        // over every unfinished slot; prints each slot's output hash and the aggregate rate
        anyhow::ensure!(prefill > 0, "Q4_BATCH_TEST needs --prefill");
        let prompts: Vec<String> = std::fs::read_to_string(&file)?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
        let ns = prompts.len();
        anyhow::ensure!(ns >= 1 && ns <= eng.nseq && ns <= 8, "{ns} prompts for {} slots (Q4_SEQS)", eng.nseq);
        eng.enable_verify(7)?;
        eng.offload_prepare(false)?; // MoE offload: T0 into what the buffers above leave
        let mut outs: Vec<Vec<u32>> = vec![];
        let t0 = std::time::Instant::now();
        for (i, text) in prompts.iter().enumerate() {
            let msgs = vec![serde_json::json!({"role": "user", "content": text})];
            let segs = tokenizer::chat::encode(&msgs, None, &tokenizer::chat::EncodeOpts { add_generation_prompt: true, ..Default::default() }).map_err(|e| anyhow::anyhow!(e))?;
            let ids = tokenizer::chat::to_ids(&tok, &segs);
            eng.select_seq(i)?;
            eng.reset()?;
            outs.push(vec![eng.prefill(&ids)?]);
        }
        let tp = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let (mut steps, mut toks) = (0usize, 0usize);
        loop {
            let rows: Vec<(usize, u32)> = (0..ns).filter(|&i| outs[i].len() < n && *outs[i].last().unwrap() != tokenizer::IM_END).map(|i| (i, *outs[i].last().unwrap())).collect();
            if rows.is_empty() {
                break;
            }
            let o = eng.step_batch(&rows)?;
            for (r, &(i, _)) in rows.iter().enumerate() {
                outs[i].push(o[r]);
            }
            steps += 1;
            toks += rows.len();
        }
        let td = t1.elapsed().as_secs_f64();
        for (i, o) in outs.iter().enumerate() {
            let text = tok.decode(o);
            if let Ok(dir) = std::env::var("Q4_BATCH_OUT") {
                std::fs::write(format!("{dir}/slot{i}.txt"), &text)?;
            }
            let h = text.bytes().fold(0xcbf29ce484222325u64, |a, b| (a ^ b as u64).wrapping_mul(0x100000001b3));
            println!("slot {i}: {} tokens, fnv {:016x}: {}", o.len(), h, text.chars().take(80).collect::<String>().replace('\n', " "));
        }
        for (k, n, w, c) in eng.vsplit_stats() {
            eprintln!("vsplit {k:<7} {n:>5} points  wait {w:>7.1} us  cpu {c:>7.1} us");
        }
        eprintln!("batch: {ns} slots, prefill {tp:.2} s, {steps} steps {toks} tokens in {td:.2} s: {:.1} ms/step, {:.1} tok/s aggregate", td * 1e3 / steps.max(1) as f64, toks as f64 / td);
        return Ok(());
    }
    if let Some(text) = prompt {
        let msgs = vec![serde_json::json!({"role": "user", "content": text})];
        let segs = tokenizer::chat::encode(&msgs, None, &tokenizer::chat::EncodeOpts { add_generation_prompt: true, ..Default::default() })
            .map_err(|e| anyhow::anyhow!(e))?;
        let ids = tokenizer::chat::to_ids(&tok, &segs);
        // MTP position convention: vLLM runs the draft for (hidden at i, token i + 1) at position i (shift 1);
        // Q4_MTP_POS_NEXT=1 uses i + 1
        let mtp_shift: u32 = if std::env::var("Q4_MTP_POS_NEXT").is_ok_and(|v| v == "1") { 0 } else { 1 };
        if mtp_k > 0 {
            eng.enable_mtp()?;
            if prefill == 0 {
                eng.enable_prefill(mtp_k + 1)?;
            }
            // prompt-lookup drafts may run up to 3 drafts (the <= 4 row verify kernels)
            let vkmax = mtp_k.max(if std::env::var("Q4_LOOKUP").map_or(true, |v| v != "0") { runtime::engine::lookup_k() } else { 0 });
            eng.enable_verify(vkmax)?;
            eng.offload_prepare(false)?;
            // prompt token by token with an MTP step after each (fills the MTP layer's KV); batched later
            let t0 = std::time::Instant::now();
            let mut cur = 0;
            let mut d1 = 0;
            if prefill > 0 && mtp_shift == 1 {
                // batched: prompt chunks, each followed by the MTP layer over its rows
                (cur, d1) = match std::env::var("Q4_DBG_SAVE_AT").ok().and_then(|v| v.parse::<usize>().ok()) {
                    // the server's path: prefill_cached with a checkpoint at the given position
                    Some(at) => {
                        let (n, d, _) = eng.prefill_cached(&ids, Some(at))?;
                        (n, d)
                    }
                    None => eng.prefill_mtp(&ids)?,
                };
            } else {
                for (i, &t) in ids.iter().enumerate() {
                    cur = eng.step(t)?;
                    eng.mtp_save_hidden()?;
                    let tk = if i + 1 < ids.len() { ids[i + 1] } else { cur };
                    d1 = eng.mtp_step(tk, eng.pos - mtp_shift)?;
                }
            }
            let pre = t0.elapsed().as_secs_f64();
            let pf_stats = eng.offload_stats();
            let pf_layers = eng.offload_layer_stats();
            let mut out = vec![cur];
            let vprof = std::env::var("Q4_MTP_PROFILE").is_ok_and(|v| v == "1");
            let _spec_times_report = SpecTimes(&eng.spec_times as *const _);
            if vprof {
                eng.enable_profiling_n(65536)?; // verify chunks run on the immediate list: per-kernel times
                eng.prof.clear();
            }
            let (mut steps, mut accepted, mut drafted, mut lookups) = (0usize, 0usize, 0usize, 0usize);
            let (mut lk_drafted, mut lk_accepted) = (0usize, 0usize);
            let (mut tv, mut tk, mut tm) = (0f64, 0f64, 0f64);
            let t1 = std::time::Instant::now();
            while out.len() < n && cur != tokenizer::IM_END && eng.policy.on {
                // the speculative step policy (drafts per step from calibrated draft chances and measured costs)
                let st = eng.spec_step(cur, d1, mtp_k, vkmax, 0.0)?;
                steps += 1;
                accepted += st.accepted;
                drafted += st.drafts;
                if st.lookup {
                    lookups += 1;
                    lk_drafted += st.drafts;
                    lk_accepted += st.accepted;
                }
                out.extend_from_slice(&st.out);
                cur = *st.out.last().unwrap();
                d1 = st.d1;
                if st.out.contains(&tokenizer::IM_END) {
                    break;
                }
            }
            if eng.policy.on {
                eprintln!("{}", eng.policy.summary());
            }
            while out.len() < n && cur != tokenizer::IM_END && !eng.policy.on {
                // adaptive k (Strata / c0ven): keep drafting while the last draft's probability >= tau, up to k
                let tau: f32 = std::env::var("Q4_MTP_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let (toks, lk) = eng.drafts(cur, d1, mtp_k, vkmax, tau)?;
                if lk {
                    lookups += 1;
                }
                let tq = std::time::Instant::now();
                let o = eng.verify(&toks)?;
                tv += tq.elapsed().as_secs_f64();
                let tq = std::time::Instant::now();
                let mut r = 1;
                while r < toks.len() && o[r - 1] == toks[r] {
                    r += 1;
                }
                eng.keep(r, toks.len())?;
                if lk {
                    lk_drafted += toks.len() - 1;
                    lk_accepted += r - 1;
                }
                tk += tq.elapsed().as_secs_f64();
                steps += 1;
                accepted += r - 1;
                drafted += toks.len() - 1;
                out.extend_from_slice(&o[..r]);
                cur = o[r - 1];
                if o[..r].contains(&tokenizer::IM_END) {
                    break;
                }
                let tq = std::time::Instant::now();
                if std::env::var("Q4_MTP_CATCHUP").map_or(true, |v| v != "0") {
                    // every kept row writes its MTP KV; the last row's MTP output is the next draft
                    let mut ids: Vec<u32> = toks[1..r].to_vec();
                    ids.push(cur);
                    d1 = eng.mtp_catchup(&ids)?;
                } else {
                    eng.mtp_hidden_from_row(r - 1)?;
                    d1 = eng.mtp_step(cur, eng.pos - mtp_shift)?;
                }
                tm += tq.elapsed().as_secs_f64();
            }
            let sd = steps.max(1) as f64 / 1e3;
            eprintln!("per verify step: verify {:.1} ms, keep {:.1} ms, mtp {:.1} ms; {lookups} steps with prompt-lookup drafts ({lk_accepted}/{lk_drafted} accepted)", tv / sd, tk / sd, tm / sd);
            if vprof {
                let sd = steps.max(1) as f64;
                let mut rows: Vec<_> = eng.prof.iter().map(|(k, v)| (*k, *v)).collect();
                rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
                let total: f64 = rows.iter().map(|r| r.1.1).sum();
                for (name, (cnt, ns)) in rows.iter().take(24) {
                    eprintln!("verify {:<22} {:>6.1} launches/step {:>8.3} ms/step", name, *cnt as f64 / sd, ns / sd / 1e6);
                }
                eprintln!("verify kernel time {:.2} ms/step", total / sd / 1e6);
                if std::env::var("Q4_PROF_SHAPES").is_ok_and(|v| v == "1") {
                    let mut rows: Vec<_> = eng.prof_shape.iter().collect();
                    rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
                    for ((name, a, b), (cnt, ns)) in rows.into_iter().take(30) {
                        eprintln!("vshape {:<22} {:>6} {:>6} {:>6.1} launches/step {:>8.1} us/launch {:>7.3} ms/step", name, a, b, *cnt as f64 / sd, ns / *cnt as f64 / 1e3, ns / sd / 1e6);
                    }
                }
            }
            for (k, n, w, c) in eng.vsplit_stats() {
                eprintln!("vsplit {k:<7} {n:>5} points  wait {w:>7.1} us  cpu {c:>7.1} us");
            }
            let dec = t1.elapsed().as_secs_f64();
            if let Some(e) = out.iter().position(|&t| t == tokenizer::IM_END) {
                out.truncate(e + 1);
            }
            out.truncate(n);
            println!("{}", tok.decode(&out));
            eprintln!("prompt {} tokens {:.2} s; MTP k={mtp_k}: {} tokens in {steps} verify steps, accepted {accepted}/{} drafts ({:.3}), {:.1} ms/token",
                ids.len(), pre, out.len(), drafted, accepted as f64 / drafted.max(1) as f64, dec * 1e3 / (out.len().max(2) - 1) as f64);
            if let Some(s) = eng.offload_stats() {
                offload_report(&s, ids.len() + out.len());
                if let Some(p) = pf_stats {
                    offload_report_decode(&s, &p, out.len());
                    if let (Some(a), Some(b)) = (pf_layers.as_ref(), eng.offload_layer_stats()) {
                        offload_report_layers(a, &b, out.len());
                    }
                }
            }
            return Ok(());
        }
        if mtp_measure {
            // token by token; after each target step the MTP head drafts the token after next (P8 check)
            eng.enable_mtp()?;
            let mut next = 0;
            let mut draft = 0;
            for (i, &t) in ids.iter().enumerate() {
                next = eng.step(t)?;
                eng.mtp_save_hidden()?;
                let tok = if i + 1 < ids.len() { ids[i + 1] } else { next };
                draft = eng.mtp_step(tok, eng.pos - mtp_shift)?;
            }
            let (mut hit, mut tot) = (0usize, 0usize);
            let mut out = vec![next];
            let t1 = std::time::Instant::now();
            for _ in 1..n {
                let nx = eng.step(next)?;
                tot += 1;
                hit += (nx == draft) as usize;
                eng.mtp_save_hidden()?;
                draft = eng.mtp_step(nx, eng.pos - mtp_shift)?;
                next = nx;
                out.push(next);
                if next == tokenizer::IM_END { break; }
            }
            println!("{}", tok.decode(&out));
            eprintln!("MTP acceptance (k=1): {hit}/{tot} = {:.3}; {:.1} ms per target+MTP step", hit as f64 / tot.max(1) as f64, t1.elapsed().as_secs_f64() * 1e3 / tot.max(1) as f64);
            return Ok(());
        }
        eng.offload_prepare(false)?;
        let t0 = std::time::Instant::now();
        let mut next = 0;
        if prefill > 0 {
            let pprof = std::env::var("Q4_PF_PROFILE").is_ok_and(|v| v == "1");
            if pprof {
                eng.enable_profiling_n(65536)?;
            }
            let tp = std::time::Instant::now();
            next = eng.prefill(&ids)?;
            if pprof {
                let wall = tp.elapsed().as_secs_f64() * 1e3;
                let total: f64 = eng.prof.values().map(|v| v.1).sum::<f64>() / 1e6;
                let mut rows: Vec<_> = eng.prof.iter().map(|(k, v)| (*k, *v)).collect();
                rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
                for (name, (cnt, ns)) in rows {
                    eprintln!("prefill {:<20} {:>7} launches {:>9.2} ms {:>5.1}%", name, cnt, ns / 1e6, ns / 1e6 / total * 100.0);
                }
                eprintln!("prefill kernel time {total:.1} ms, wall {wall:.1} ms ({} tokens)", ids.len());
                eng.prof.clear();
            }
        } else {
            for &t in &ids {
                next = eng.step(t)?;
            }
        }
        let pre = t0.elapsed().as_secs_f64();
        let pf_stats = eng.offload_stats();
        let pf_layers = eng.offload_layer_stats();
        eng.reset_split_stats();
        if profile {
            eng.enable_profiling()?;
        }
        let mut out = vec![next];
        let t1 = std::time::Instant::now();
        for _ in 1..n {
            next = eng.step(next)?;
            out.push(next);
            if next == tokenizer::IM_END { break; }
        }
        let dec = t1.elapsed().as_secs_f64();
        println!("{}", tok.decode(&out));
        eprintln!("prompt {} tokens {:.2} s ({:.1} ms/token eager), generated {} tokens {:.1} ms/token", ids.len(), pre, pre * 1e3 / ids.len() as f64, out.len(), dec * 1e3 / (out.len().max(2) - 1) as f64);
        if let Some(s) = eng.offload_stats() {
            offload_report(&s, ids.len() + out.len());
            if let Some(p) = pf_stats {
                offload_report_decode(&s, &p, out.len());
                if let (Some(a), Some(b)) = (pf_layers.as_ref(), eng.offload_layer_stats()) {
                    offload_report_layers(a, &b, out.len());
                }
            }
            if let Ok(p) = std::env::var("Q4_EXPERT_HEAT_OUT") {
                eng.offload_save_heat(Some(std::path::Path::new(&p)))?;
            }
            if let Some((copied, written, hand)) = eng.kv_cpu_stats() {
                let toks = (ids.len() + out.len()) as f64;
                eprintln!("KV in CPU memory: {copied} rows copied into staging ({:.0} per token), {written} written back, {hand} handoffs", copied as f64 / toks);
            }
            eprintln!("GPU-visible allocations: {:.2} GB now, {:.2} GB peak (device reports {:.2} GB)", gpu.allocated() as f64 / 1e9, gpu.peak_allocated() as f64 / 1e9, gpu.info.global_mem as f64 / 1e9);
        }
        for (k, n, wait_us, cpu_us, gbs) in eng.split_stats() {
            eprintln!("split {k:<10} {:>5} points/step  wait-for-x {wait_us:>7.1} us  cpu {cpu_us:>7.1} us  {gbs:>5.1} GB/s", n / (out.len() as u64 - 1).max(1));
        }
        if profile {
            let steps = (out.len() - 1).max(1) as f64;
            let total: f64 = eng.prof.values().map(|v| v.1).sum();
            let mut rows: Vec<_> = eng.prof.iter().collect();
            rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
            for (name, (cnt, ns)) in rows {
                eprintln!("{:<16} {:>6} launches/step {:>8.3} ms/step {:>5.1}%", name, *cnt as f64 / steps, ns / steps / 1e6, ns / total * 100.0);
            }
            eprintln!("kernel time {:.2} ms/step over {} steps", total / steps / 1e6, steps);
            let (tn, span, busy) = eng.timeline_tot;
            if tn > 0 {
                let tn = tn as f64;
                let gaps: f64 = eng.timeline.values().map(|v| v.1).sum();
                eprintln!("timeline: GPU span {:.3} ms/step, kernels busy {:.3}, gaps {:.3} ({} steps)", span / tn / 1e6, busy / tn / 1e6, gaps / tn / 1e6, tn);
                let mut rows: Vec<_> = eng.timeline.iter().collect();
                rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
                for (k, (cnt, ms)) in eng.host_phases.borrow().iter() {
                    eprintln!("host {:<30} {:>7.3} ms/step ({} steps)", k, ms / *cnt as f64, cnt);
                }
                for ((p, n), (cnt, ns)) in rows.into_iter().take(25) {
                    eprintln!("gap {:<22} -> {:<22} {:>6.1}/step {:>7.2} us each {:>7.3} ms/step", p, n, *cnt as f64 / tn, ns / *cnt as f64 / 1e3, ns / tn / 1e6);
                }
            }
            if std::env::var("Q4_PROF_SHAPES").is_ok_and(|v| v == "1") {
                // per kernel and first two u32 arguments (a GEMV's N, K): launches, time per launch, time per step
                let mut rows: Vec<_> = eng.prof_shape.iter().collect();
                rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
                for ((name, a, b), (cnt, ns)) in rows.into_iter().take(40) {
                    eprintln!("shape {:<22} {:>6} {:>6} {:>6.1} launches/step {:>8.1} us/launch {:>7.3} ms/step", name, a, b, *cnt as f64 / steps, ns / *cnt as f64 / 1e3, ns / steps / 1e6);
                }
            }
        }
        return Ok(());
    }
    for g in golden {
        let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(g)?)?;
        let prompt: Vec<u32> = rec["prompt_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let gold: Vec<u32> = rec["gen_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let steps = rec["steps"].as_array().unwrap();
        eng.reset()?;
        let mut got = 0;
        if prefill > 0 {
            got = eng.prefill(&prompt)?;
        } else {
            for &t in &prompt {
                got = eng.step(t)?;
            }
        }
        let fp32: Option<serde_json::Value> = std::fs::read_to_string(g.to_string_lossy().replace(".bf16.json", ".fp32.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok());
        let (mut exact, mut undetermined, mut wrong) = (0, 0, 0);
        let mut detail = vec![];
        // Deviation of the top-5 logits: engine vs fp32, transformers-bf16 vs fp32, engine vs transformers-bf16.
        let (mut d_e32, mut d_b32, mut d_eb) = (vec![], vec![], vec![]);
        for i in 0..gold.len() {
            let ids: Vec<u32> = steps[i]["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let lg: Vec<f32> = steps[i]["logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
            let l = eng.logits();
            for j in 0..5 {
                d_eb.push((l[ids[j] as usize] - lg[j]).abs());
            }
            let mut fp32_gap = None;
            if let Some(f) = &fp32 {
                let fs = &f["steps"][i];
                let fids: Vec<u32> = fs["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
                let flg: Vec<f32> = fs["logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                for j in 0..5 {
                    d_e32.push((l[fids[j] as usize] - flg[j]).abs());
                    if let Some(k) = ids.iter().position(|&x| x == fids[j]) {
                        d_b32.push((lg[k] - flg[j]).abs());
                    }
                }
                fp32_gap = Some(flg[0] - flg[1]);
            }
            let gap = lg[0] - lg[1];
            let ulp = f32::from_bits(lg[0].abs().to_bits() & 0x7f80_0000) * 2f32.powi(-7);
            if got == gold[i] {
                exact += 1;
            } else if gap <= ulp && ids[1] == got {
                undetermined += 1;
            } else {
                wrong += 1;
                detail.push(serde_json::json!({"step": i, "oracle": gold[i], "engine": got, "oracle_gap": gap, "fp32_gap": fp32_gap,
                    "engine_logit_oracle_tok": l[gold[i] as usize], "engine_logit_engine_tok": l[got as usize]}));
            }
            if i + 1 < gold.len() {
                got = eng.step(gold[i])?;
            }
        }
        let stat = |v: &Vec<f32>| -> serde_json::Value {
            if v.is_empty() { return serde_json::Value::Null; }
            let mut s = v.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            serde_json::json!({"mean": s.iter().sum::<f32>() / s.len() as f32, "p95": s[s.len() * 95 / 100], "max": s[s.len() - 1]})
        };
        println!("{}", serde_json::json!({"golden": rec["name"], "steps": gold.len(), "exact": exact, "undetermined": undetermined,
            "wrong": wrong, "mismatches": detail, "top5_logit_abs_dev": {"engine_vs_fp32": stat(&d_e32),
            "transformers_bf16_vs_fp32": stat(&d_b32), "engine_vs_transformers_bf16": stat(&d_eb)}}));
    }
    Ok(())
}

/// The MoE offload's expert sources over a decode run of `toks` tokens (prompt and generated).
fn offload_report(s: &runtime::offload::Stats, toks: usize) {
    let all = (s.t0 + s.t1 + s.pf_hit + s.miss).max(1) as f64;
    let pc = |v: u64| 100.0 * v as f64 / all;
    eprintln!(
        "offload: expert uses T0 {:.1}%, T1 {:.1}%, prefetched {:.1}%, read at the handoff {:.1}% ({:.1} per token); {} prefetch reads ({:.0}% used); {:.2} s waiting for reads",
        pc(s.t0), pc(s.t1), pc(s.pf_hit), pc(s.miss), s.miss as f64 / toks.max(1) as f64, s.prefetched, 100.0 * s.pf_hit as f64 / s.prefetched.max(1) as f64, s.stall_s
    );
}

/// The expert sources of the decode phase alone: `s` minus the stats `p` at the end of the prefill.
fn offload_report_decode(s: &runtime::offload::Stats, p: &runtime::offload::Stats, toks: usize) {
    if s.skipped > p.skipped {
        eprintln!("offload, decode only: {:.2} expert uses per token skipped (Q4_EXPERT_SKIP_MISSING=0: exact)", (s.skipped - p.skipped) as f64 / toks.max(1) as f64);
    }
    let (t0, t1, pf, miss) = (s.t0 - p.t0, s.t1 - p.t1, s.pf_hit - p.pf_hit, s.miss - p.miss);
    let all = (t0 + t1 + pf + miss).max(1) as f64;
    let pc = |v: u64| 100.0 * v as f64 / all;
    eprintln!(
        "offload, decode only: expert uses T0 {:.1}%, T1 {:.1}%, prefetched {:.1}%, read at the handoff {:.1}% ({:.2} per token); {} prefetch reads ({:.0}% used); {:.2} s waiting for reads ({:.2} ms per token)",
        pc(t0), pc(t1), pc(pf), pc(miss), miss as f64 / toks.max(1) as f64, s.prefetched - p.prefetched,
        if s.prefetched > p.prefetched { 100.0 * pf as f64 / (s.prefetched - p.prefetched) as f64 } else { 0.0 }, s.stall_s - p.stall_s, (s.stall_s - p.stall_s) * 1e3 / toks.max(1) as f64
    );
}

/// The decode phase's reads at the handoff per layer (`b` minus `a`, the counts at the end of the prefill): the
/// layers with the most, and the share of the first layers (no earlier layer predicts them within a step).
fn offload_report_layers(a: &[[u64; 4]], b: &[[u64; 4]], toks: usize) {
    let miss: Vec<u64> = a.iter().zip(b).map(|(a, b)| b[3] - a[3]).collect();
    let all = miss.iter().sum::<u64>().max(1) as f64;
    let mut top: Vec<(usize, u64)> = miss.iter().copied().enumerate().collect();
    top.sort_by_key(|v| std::cmp::Reverse(v.1));
    let first: u64 = miss.iter().take(2).sum();
    eprintln!(
        "offload, decode only: reads at the handoff by layer (per token): {}; layers 0-1 {:.0}% of them",
        top.iter().take(10).map(|(l, n)| format!("L{l} {:.2}", *n as f64 / toks.max(1) as f64)).collect::<Vec<_>>().join(", "),
        100.0 * first as f64 / all
    );
}

/// Prints the Q4_SPEC_TIMES stage times when dropped (end of an MTP decode).
struct SpecTimes(*const std::cell::RefCell<std::collections::BTreeMap<&'static str, (u64, f64)>>);
impl Drop for SpecTimes {
    fn drop(&mut self) {
        let st = unsafe { &*self.0 }.borrow();
        for (k, (n, ms)) in st.iter() {
            eprintln!("spec stage {k:<16} {n:>5} x {:>7.2} ms = {:>8.1} ms", ms / *n as f64, ms);
        }
    }
}
