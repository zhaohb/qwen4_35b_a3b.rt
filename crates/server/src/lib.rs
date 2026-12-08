//! P5 OpenAI-compatible server (plan §5): axum on tokio; one OS thread owns Level Zero and the engine and serves
//! one request at a time (single slot); tokens go back over a channel. Chat encoding and response parsing are the
//! parity-tested tokenizer ports (chat::encode, response::parse_ids). Greedy requests use MTP speculative decoding
//! when enabled; sampled requests decode token by token with host-side sampling. Prefix cache: the engine keeps a
//! checkpoint before the last request's generation prompt; a prompt that extends it prefills only the rest.
//! Dropping a request's receiver (client gone, stop string hit) ends its generation at the next token.
//! Requests with token constraints (tool_choice none / required / named, parallel_tool_calls false), logit_bias,
//! penalties or logprobs pick every token on the host from the step's logits row (plan §5.3); the rest use the
//! GPU argmax (greedy, with MTP) or the host sampler.
use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizer::{IM_END, THINK, THINK_END, TOOL_CALL, TOOL_CALL_END, Tokenizer};

mod anthropic;

pub struct ServeOpts {
    pub model: std::path::PathBuf,
    pub host: String,
    pub port: u16,
    pub max_ctx: usize,
    pub prefill: usize,
    pub mtp: usize,
    /// CPU+GPU split (head fraction, threads, GDN fraction).
    pub split: Option<(f64, usize, f64)>,
    pub served_name: String,
    /// Sequence slots (continuous batching; 1 = one request at a time).
    pub slots: usize,
    /// KV pool for the slots (GB; 0 = 8 for checkpoints over 64 GB, else 12).
    pub kv_pool_gb: f64,
    /// Temperature for requests that do not set one (generation_config: 1.0; 0 = greedy, which uses MTP).
    pub default_temperature: f64,
}

#[derive(Clone, Copy, Debug)]
struct Sampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    seed: u64,
}

/// Per-request token controls applied on the host (plan §5.3 / §5.4).
#[derive(Clone, Debug, Default)]
struct Control {
    /// tool_choice "none": <tool_call> is masked.
    no_tools: bool,
    /// tool_choice "required" or a named function: after the reasoning, <tool_call> (+ `call_prefix`) is forced and
    /// the end tokens are masked until a call has closed.
    require_call: bool,
    call_prefix: Vec<u32>,
    /// parallel_tool_calls false: <|im_end|> is forced after the first </tool_call>.
    single_call: bool,
    /// The generation starts in the reasoning (prompt ends in <think>).
    think: bool,
    bias: Vec<(u32, f32)>,
    presence: f32,
    frequency: f32,
    repetition: f32,
    /// top_logprobs (Some(0): only the chosen token's logprob).
    logprobs: Option<usize>,
    /// End tokens masked for the first `min_tokens` tokens (vLLM extension) / always (`ignore_eos`).
    min_tokens: usize,
    ignore_eos: bool,
}

impl Control {
    /// Whether tokens must be picked on the host.
    fn host(&self) -> bool {
        self.no_tools || self.require_call || self.single_call || !self.bias.is_empty() || self.presence != 0.0 || self.frequency != 0.0
            || self.repetition != 1.0 || self.logprobs.is_some() || self.min_tokens > 0 || self.ignore_eos
    }
}

/// Logprob of the chosen token and the top alternatives (raw logits, before penalties / temperature).
struct Lp {
    lp: f32,
    top: Vec<(u32, f32)>,
}

enum Ev {
    Token(u32, Option<Lp>),
    Done { prompt: usize, cached: usize, length: bool },
    Error(String),
}

struct Job {
    ids: Vec<u32>,
    /// Prefix-cache checkpoint position: the prompt without its generation prompt.
    save_at: Option<usize>,
    max_new: usize,
    sampling: Sampling,
    ctl: Control,
    /// Images: (index of the first <|image_pad|> in ids, preprocessed image), in prompt order.
    media: Vec<(usize, vision::Image)>,
    tx: tokio::sync::mpsc::UnboundedSender<Ev>,
}

struct App {
    jobs: std::sync::Mutex<std::sync::mpsc::Sender<Job>>,
    tok: Tokenizer,
    max_ctx: usize,
    name: String,
    /// Temperature when a request sets none (--default-temperature).
    default_temperature: f64,
    ready: std::sync::atomic::AtomicBool,
    counter: AtomicU64,
    /// Requests queued or running (429 past Q4_MAX_QUEUE, default 16).
    pending: std::sync::atomic::AtomicUsize,
    /// Scheduler state for GET /v1/metrics (written by the engine thread).
    metrics: std::sync::Mutex<Metrics>,
    started: std::time::Instant,
    /// MoE offload statistics published by the engine (set once the engine is up; None without the offload).
    offload: std::sync::Mutex<Option<Arc<std::sync::Mutex<runtime::offload::Snapshot>>>>,
}

/// Live scheduler state (GET /v1/metrics).
#[derive(Default)]
struct Metrics {
    slots: usize,
    waiting: usize,
    /// (slot, chunks left) of the prompt in prefill.
    prefill: Option<(usize, usize)>,
    /// (slot, prompt tokens, produced, cached, greedy) of the running requests.
    running: Vec<(usize, usize, usize, usize, bool)>,
    /// Last 64 steps: (ms, rows, tokens emitted).
    steps: std::collections::VecDeque<(f64, usize, usize)>,
    requests_total: u64,
    tokens_total: u64,
}

impl Metrics {
    fn step(&mut self, ms: f64, rows: usize, toks: usize) {
        if self.steps.len() == 64 {
            self.steps.pop_front();
        }
        self.steps.push_back((ms, rows, toks));
        self.tokens_total += toks as u64;
    }
}

/// xorshift64* per request (seeded): reproducible sampling.
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// temperature -> top-k -> top-p -> min-p over the logits of the valid vocabulary.
fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> u32 {
    let n = (tokenizer::FIRST_UNUSED as usize).min(logits.len());
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let k = if s.top_k == 0 { n } else { s.top_k.min(n) };
    idx.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap());
    idx.truncate(k);
    idx.sort_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap().then(a.cmp(b)));
    let mx = logits[idx[0] as usize];
    let mut p: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - mx) / s.temperature).exp()).collect();
    let sum: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= sum);
    let mut keep = p.len();
    let mut acc = 0.0;
    for (j, &x) in p.iter().enumerate() {
        acc += x;
        if acc >= s.top_p {
            keep = j + 1;
            break;
        }
    }
    let pmax = p[0];
    keep = p[..keep].iter().take_while(|&&x| x >= s.min_p * pmax).count().max(1);
    let total: f32 = p[..keep].iter().sum();
    let mut r = rng.next_f32() * total;
    for j in 0..keep {
        r -= p[j];
        if r <= 0.0 {
            return idx[j];
        }
    }
    idx[keep - 1]
}

fn engine_thread(o: ServeOpts, rx: std::sync::mpsc::Receiver<Job>, ready: Arc<App>) -> Result<()> {
    let m = model::ModelDesc::load(&o.model)?;
    let ck = loader::Checkpoint::open(&o.model)?;
    let gpu = ze::Gpu::open()?;
    let (w, st) = runtime::weights::Weights::load(&gpu, &m, &ck)?;
    eprintln!("weights: {:.1} GB in {:.1} s", st.bytes as f64 / 1e9, st.seconds);
    let mut eng = runtime::engine::Engine::new_seqs(&gpu, m, w, o.max_ctx, o.slots.max(1))?;
    if let Some((frac, threads, gdn)) = o.split {
        eng.enable_split(frac, threads, gdn)?;
    }
    let chunk = o.prefill.max(o.mtp + 1);
    if chunk > 1 {
        eng.enable_prefill(chunk)?;
    }
    if o.mtp > 0 {
        eng.enable_mtp()?;
        eng.enable_verify(o.mtp.max(if std::env::var("Q4_LOOKUP").map_or(true, |v| v != "0") { runtime::engine::lookup_k() } else { 0 }))?;
    }
    if chunk > 1 && std::env::var("Q4_VISION").map_or(true, |v| v != "0") && eng.enable_vision(image_pixels().1 / 256).is_ok() {
        eprintln!("vision tower on: up to {} pixels per image", image_pixels().1);
    }
    if o.slots > 1 {
        anyhow::ensure!(chunk > 1, "--slots needs chunked prefill");
        eng.enable_verify(7)?;
    }
    // MoE offload: T0 into what is left after the other buffers, room kept for the prefix checkpoints
    eng.offload_prepare(true)?;
    *ready.offload.lock().unwrap() = eng.offload_monitor();
    if o.slots > 1 {
        ready.ready.store(true, Ordering::Release);
        eprintln!("ready: prefill chunk {chunk}, MTP k={}, {} sequence slots of {} positions", o.mtp, o.slots, o.max_ctx);
        return run_slots(&mut eng, rx, &o, &ready);
    }
    ready.ready.store(true, Ordering::Release);
    eprintln!("ready: prefill chunk {chunk}, MTP k={}", o.mtp);
    while let Ok(job) = rx.recv() {
        ready.metrics.lock().unwrap().running = vec![(0, job.ids.len(), 0, 0, job.sampling.temperature <= 0.0)];
        let t0 = std::time::Instant::now();
        let r = run_job(&mut eng, &job, o.mtp, chunk > 1);
        {
            let mut m = ready.metrics.lock().unwrap();
            m.running.clear();
            m.requests_total += 1;
            m.step(t0.elapsed().as_secs_f64() * 1e3, 1, 0);
        }
        if let Err(e) = r {
            let _ = job.tx.send(Ev::Error(format!("{e:#}")));
        }
        ready.pending.fetch_sub(1, Ordering::AcqRel);
    }
    Ok(())
}

/// Scheduler timing log (Q4_SCHED_LOG=1).
fn slog() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q4_SCHED_LOG").is_ok_and(|v| v == "1"))
}

/// A request running in a sequence slot (continuous batching).
struct Run {
    job: Job,
    seq: usize,
    /// The last emitted token, not yet run through the model.
    cur: u32,
    /// Its MTP draft (None after batch steps: the next lone step is a plain one).
    d1: Option<u32>,
    produced: usize,
    cached: usize,
    rng: Rng,
    pick: Picker,
    done: bool,
}

impl Run {
    fn greedy(&self) -> bool {
        self.job.sampling.temperature <= 0.0
    }
    fn host(&self) -> bool {
        self.job.ctl.host()
    }
    /// Chooses the token after `cur` (greedy argmax `amax`, or from the logits) and sends it.
    fn take(&mut self, amax: u32, logits: Option<Vec<f32>>) -> u32 {
        let (t, lp) = match logits {
            Some(lg) if self.host() || !self.greedy() => {
                let lp = self.job.ctl.logprobs.map(|n| (logprobs(&lg, n), lg.clone()));
                let t = if self.host() { self.pick.next(lg, self.greedy(), &self.job.sampling, &mut self.rng) } else { sample(&lg, &self.job.sampling, &mut self.rng) };
                (t, lp.map(|((lse, top), raw)| Lp { lp: raw[t as usize] - lse, top }))
            }
            _ => (amax, None),
        };
        self.emit(t, lp);
        t
    }
    fn emit(&mut self, t: u32, lp: Option<Lp>) {
        self.produced += 1;
        self.cur = t;
        let gone = self.job.tx.send(Ev::Token(t, lp)).is_err();
        if gone || t == IM_END || t == tokenizer::ENDOFTEXT || self.produced >= self.job.max_new {
            self.done = true;
        }
    }
}

/// Continuous batching (--slots > 1): requests join free sequence slots (the free slot whose history shares the
/// longest prefix with the prompt, so a conversation returns to the slot holding its KV and checkpoints) and leave
/// when done. Every step runs all running requests: alone, the single-sequence path (MTP for greedy requests);
/// two or more, one batch step (rows = slots; logits rows when a request samples or has host controls).
fn run_slots(eng: &mut runtime::engine::Engine<'_>, rx: std::sync::mpsc::Receiver<Job>, o: &ServeOpts, app: &Arc<App>) -> Result<()> {
    let ns = o.slots;
    let vkmax = o.mtp.max(if std::env::var("Q4_LOOKUP").map_or(true, |v| v != "0") { runtime::engine::lookup_k() } else { 0 });
    let mut waiting: std::collections::VecDeque<Job> = Default::default();
    let mut runs: Vec<Run> = vec![];
    let mut busy = vec![false; ns];
    let mut used = vec![0u64; ns];
    let mut clock = 0u64;
    let ckpt_end = std::env::var("Q4_CKPT_END").map_or(true, |v| v != "0");
    // a prompt is prefilled chunk by chunk; after each chunk the running requests are owed decode time (share of
    // the chunk's time, Q4_PF_DECODE_SHARE, default 0.5: c0ven's prompt / decode split) before the next chunk
    let share: f64 = std::env::var("Q4_PF_DECODE_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let mut pf: Option<(Job, usize, runtime::engine::PrefillPlan)> = None;
    let mut owed_ms = 0.0f64;
    loop {
        // new requests (block only when idle)
        if runs.is_empty() && waiting.is_empty() && pf.is_none() {
            match rx.recv() {
                Ok(j) => waiting.push_back(j),
                Err(_) => return Ok(()),
            }
        }
        while let Ok(j) = rx.try_recv() {
            waiting.push_back(j);
        }
        // admission: one prompt in prefill at a time, in a free slot
        if pf.is_none() {
            if let (Some(_), true) = (waiting.front(), busy.iter().any(|b| !b)) {
                let job = waiting.pop_front().unwrap();
                let s = (0..ns).filter(|&s| !busy[s]).max_by_key(|&s| (eng.seq_common_prefix(s, &job.ids), std::cmp::Reverse(used[s]))).unwrap();
                clock += 1;
                used[s] = clock;
                let r = (|| -> Result<runtime::engine::PrefillPlan> {
                    eng.select_seq(s)?;
                    eng.prefill_media_plan(&job.ids, job.save_at, &job.media)
                })();
                match r {
                    Ok(plan) => {
                        busy[s] = true;
                        if slog() {
                            eprintln!("sched: admit slot {s}, prompt {} tokens ({} reused), {} chunks", job.ids.len(), plan.reused, plan.remaining());
                        }
                        pf = Some((job, s, plan));
                    }
                    Err(e) => {
                        let _ = job.tx.send(Ev::Error(format!("{e:#}")));
                        app.pending.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            }
        }
        let live: Vec<usize> = (0..runs.len()).filter(|&i| !runs[i].done).collect();
        // a prefill chunk once the running requests have had their decode time
        if pf.is_some() && (owed_ms <= 0.0 || live.is_empty()) {
            let (job, s, mut plan) = pf.take().unwrap();
            let tc = std::time::Instant::now();
            let r = eng.select_seq(s).and_then(|_| eng.prefill_run(&mut plan, 1));
            let ms = tc.elapsed().as_secs_f64() * 1e3;
            if slog() {
                eprintln!("sched: prefill chunk slot {s}: {ms:.0} ms, {} chunks left, {} decoding", plan.remaining(), live.len());
            }
            if !live.is_empty() {
                owed_ms += ms * share;
            }
            match r {
                Ok(Some((t, d1, cached))) => {
                    let pick = Picker::new(&job.ctl, &job.ids);
                    let rng = Rng(job.sampling.seed | 1);
                    let mut run = Run { job, seq: s, cur: 0, d1: Some(d1), produced: 0, cached, rng, pick, done: false };
                    let lg = if run.host() || !run.greedy() { Some(eng.logits()) } else { None };
                    run.take(t, lg);
                    runs.push(run);
                }
                Ok(None) => pf = Some((job, s, plan)),
                Err(e) => {
                    let _ = job.tx.send(Ev::Error(format!("{e:#}")));
                    busy[s] = false;
                    app.pending.fetch_sub(1, Ordering::AcqRel);
                }
            }
            if pf.is_some() && live.is_empty() {
                continue;
            }
        }
        // one step over the running requests
        let live: Vec<usize> = (0..runs.len()).filter(|&i| !runs[i].done).collect();
        let produced_before: usize = live.iter().map(|&i| runs[i].produced).sum();
        let tstep = std::time::Instant::now();
        let r = (|| -> Result<()> {
            if live.len() == 1 {
                let run = &mut runs[live[0]];
                eng.select_seq(run.seq)?;
                if run.greedy() && !run.host() && o.mtp > 0 {
                    match run.d1 {
                        Some(d1) => {
                            let tau: f32 = std::env::var("Q4_MTP_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                            let st = eng.spec_step(run.cur, d1, o.mtp, vkmax, tau)?;
                            for &t in &st.out {
                                if !run.done {
                                    run.emit(t, None);
                                }
                            }
                            run.d1 = Some(st.d1);
                        }
                        None => {
                            // after batch steps: a plain step, then the MTP draft for the next one
                            let t = eng.step(run.cur)?;
                            eng.mtp_save_hidden()?;
                            run.d1 = Some(eng.mtp_step(t, eng.pos - 1)?);
                            run.emit(t, None);
                        }
                    }
                } else {
                    let t = eng.step(run.cur)?;
                    let lg = if run.host() || !run.greedy() { Some(eng.logits()) } else { None };
                    run.take(t, lg);
                    run.d1 = None;
                }
            } else if live.len() > 1 {
                let rows: Vec<(usize, u32)> = live.iter().map(|&i| (runs[i].seq, runs[i].cur)).collect();
                let need = live.iter().any(|&i| runs[i].host() || !runs[i].greedy());
                let out = eng.step_batch_l(&rows, need)?;
                for (r, &i) in live.iter().enumerate() {
                    let lg = if need && (runs[i].host() || !runs[i].greedy()) { Some(eng.batch_logits_row(r)) } else { None };
                    runs[i].take(out[r], lg);
                    runs[i].d1 = None;
                }
            }
            Ok(())
        })();
        {
            let mut m = app.metrics.lock().unwrap();
            if !live.is_empty() {
                let toks: usize = live.iter().map(|&i| runs[i].produced).sum::<usize>().saturating_sub(produced_before);
                m.step(tstep.elapsed().as_secs_f64() * 1e3, live.len(), toks);
            }
            m.waiting = waiting.len();
            m.prefill = pf.as_ref().map(|p| (p.1, p.2.remaining()));
            m.running = runs.iter().filter(|r| !r.done).map(|r| (r.seq, r.job.ids.len(), r.produced, r.cached, r.greedy())).collect();
        }
        if !live.is_empty() {
            let ms = tstep.elapsed().as_secs_f64() * 1e3;
            owed_ms = (owed_ms - ms).max(0.0);
            if slog() {
                eprintln!("sched: step {} rows {ms:.1} ms", live.len());
            }
        }
        if let Err(e) = r {
            for run in runs.iter_mut().filter(|r| !r.done) {
                let _ = run.job.tx.send(Ev::Error(format!("{e:#}")));
                run.done = true;
                run.produced = usize::MAX / 2;
            }
        }
        // finished requests leave their slots (the state after the reply kept as a checkpoint)
        let mut k = 0;
        while k < runs.len() {
            if !runs[k].done {
                k += 1;
                continue;
            }
            let run = runs.swap_remove(k);
            if run.produced < usize::MAX / 2 {
                let _ = run.job.tx.send(Ev::Done { prompt: run.job.ids.len(), cached: run.cached, length: run.produced >= run.job.max_new });
                if ckpt_end && eng.select_seq(run.seq).is_ok() {
                    let _ = eng.save_checkpoint();
                }
            }
            busy[run.seq] = false;
            app.metrics.lock().unwrap().requests_total += 1;
            app.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

fn run_job(eng: &mut runtime::engine::Engine<'_>, job: &Job, mtp: usize, prefill: bool) -> Result<()> {
    let stop = |t: u32| t == IM_END || t == tokenizer::ENDOFTEXT;
    let send = |t: u32| job.tx.send(Ev::Token(t, None)).is_ok();
    let mut produced = 0usize;
    let mut done = false;
    let greedy = job.sampling.temperature <= 0.0;
    let vkmax = mtp.max(if std::env::var("Q4_LOOKUP").map_or(true, |v| v != "0") { runtime::engine::lookup_k() } else { 0 });
    let mut cached = 0;
    let host = job.ctl.host();
    if greedy && mtp > 0 && !host {
        let (mut cur, mut d1, reused) = eng.prefill_media(&job.ids, job.save_at, &job.media)?;
        cached = reused;
        produced += 1;
        if !send(cur) || stop(cur) || produced >= job.max_new {
            done = true;
        }
        while !done {
            // drafts + verify + keep + MTP catch-up (or a plain step) chosen by the policy (Q4_MTP_POLICY=0: drafting
            // while the last draft's probability >= Q4_MTP_TAU, default 0, up to mtp)
            let tau: f32 = std::env::var("Q4_MTP_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let st = eng.spec_step(cur, d1, mtp, vkmax, tau)?;
            for &t in &st.out {
                produced += 1;
                if !send(t) || stop(t) || produced >= job.max_new {
                    done = true;
                    break;
                }
            }
            cur = *st.out.last().unwrap();
            d1 = st.d1;
        }
    } else if host {
        if prefill {
            cached = eng.prefill_media(&job.ids, job.save_at, &job.media)?.2;
        } else {
            eng.reset()?;
            for &t in &job.ids {
                eng.step(t)?;
            }
        }
        let mut rng = Rng(job.sampling.seed | 1);
        let mut pick = Picker::new(&job.ctl, &job.ids);
        loop {
            let logits = eng.logits();
            let lp = job.ctl.logprobs.map(|n| (logprobs(&logits, n), logits.clone()));
            let t = pick.next(logits, greedy, &job.sampling, &mut rng);
            let lp = lp.map(|((lse, top), raw)| Lp { lp: raw[t as usize] - lse, top });
            produced += 1;
            if job.tx.send(Ev::Token(t, lp)).is_err() || stop(t) || produced >= job.max_new {
                break;
            }
            eng.step(t)?;
        }
    } else {
        let mut rng = Rng(job.sampling.seed | 1);
        let mut next = if prefill {
            let (n, _, reused) = eng.prefill_media(&job.ids, job.save_at, &job.media)?;
            cached = reused;
            n
        } else {
            eng.reset()?;
            job.ids.iter().try_fold(0, |_, &t| eng.step(t))?
        };
        loop {
            let t = if greedy { next } else { sample(&eng.logits(), &job.sampling, &mut rng) };
            produced += 1;
            if !send(t) || stop(t) || produced >= job.max_new {
                break;
            }
            next = eng.step(t)?;
        }
    }
    let _ = job.tx.send(Ev::Done { prompt: job.ids.len(), cached, length: produced >= job.max_new });
    // the state after the reply: the next turn reuses it when its prompt repeats the reply as generated
    if prefill && std::env::var("Q4_CKPT_END").map_or(true, |v| v != "0") {
        eng.save_checkpoint()?;
    }
    Ok(())
}

/// (log-sum-exp over the valid vocabulary, top n (token, logprob)).
fn logprobs(logits: &[f32], n: usize) -> (f32, Vec<(u32, f32)>) {
    let v = &logits[..(tokenizer::FIRST_UNUSED as usize).min(logits.len())];
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx + v.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln() as f32;
    let mut idx: Vec<u32> = (0..v.len() as u32).collect();
    let n = n.min(v.len());
    if n > 0 {
        idx.select_nth_unstable_by(n - 1, |a, b| v[*b as usize].partial_cmp(&v[*a as usize]).unwrap().then(a.cmp(b)));
    }
    idx.truncate(n);
    idx.sort_by(|a, b| v[*b as usize].partial_cmp(&v[*a as usize]).unwrap().then(a.cmp(b)));
    (lse, idx.into_iter().map(|i| (i, v[i as usize] - lse)).collect())
}

/// Host token choice under a request's controls: forced tokens, masks, logit_bias, penalties, then greedy or the
/// sampler.
struct Picker {
    ctl: std::sync::Arc<Control>,
    in_reason: bool,
    in_call: bool,
    calls: usize,
    forced: std::collections::VecDeque<u32>,
    call_forced: bool,
    produced: usize,
    /// Output token counts (presence / frequency) and prompt + output tokens (repetition).
    counts: std::collections::HashMap<u32, u32>,
    seen: std::collections::HashSet<u32>,
}

impl Picker {
    fn new(ctl: &Control, prompt: &[u32]) -> Self {
        let seen = if ctl.repetition != 1.0 { prompt.iter().cloned().collect() } else { Default::default() };
        Picker { ctl: std::sync::Arc::new(ctl.clone()), in_reason: ctl.think, in_call: false, calls: 0, forced: Default::default(), call_forced: false, produced: 0, counts: Default::default(), seen }
    }

    fn next(&mut self, mut lg: Vec<f32>, greedy: bool, s: &Sampling, rng: &mut Rng) -> u32 {
        let c = self.ctl.clone();
        if c.require_call && !self.call_forced && !self.in_reason && !self.in_call && self.calls == 0 {
            self.call_forced = true;
            self.forced.push_back(TOOL_CALL);
            self.forced.extend(c.call_prefix.iter().cloned());
        }
        if c.single_call && self.calls > 0 && !self.in_call && self.forced.is_empty() {
            self.forced.push_back(IM_END);
        }
        let t = if let Some(t) = self.forced.pop_front() {
            t
        } else {
            let n = (tokenizer::FIRST_UNUSED as usize).min(lg.len());
            lg.truncate(n);
            for &(t, b) in &c.bias {
                if (t as usize) < n {
                    lg[t as usize] += b;
                }
            }
            for (&t, &k) in &self.counts {
                lg[t as usize] -= c.frequency * k as f32 + c.presence;
            }
            if c.repetition != 1.0 {
                for &t in &self.seen {
                    let x = &mut lg[t as usize];
                    *x = if *x > 0.0 { *x / c.repetition } else { *x * c.repetition };
                }
            }
            if c.no_tools {
                lg[TOOL_CALL as usize] = f32::NEG_INFINITY;
            }
            if (c.require_call && self.calls == 0) || c.ignore_eos || self.produced < c.min_tokens {
                lg[IM_END as usize] = f32::NEG_INFINITY;
                lg[tokenizer::ENDOFTEXT as usize] = f32::NEG_INFINITY;
            }
            if greedy {
                // first maximum (ties to the lower id, as the GPU argmax)
                let mut b = 0;
                for i in 1..n {
                    if lg[i] > lg[b] {
                        b = i;
                    }
                }
                b as u32
            } else {
                sample(&lg, s, rng)
            }
        };
        match t {
            THINK_END => self.in_reason = false,
            TOOL_CALL => self.in_call = true,
            TOOL_CALL_END => {
                self.in_call = false;
                self.calls += 1;
            }
            _ => {}
        }
        self.produced += 1;
        *self.counts.entry(t).or_insert(0) += 1;
        if c.repetition != 1.0 {
            self.seen.insert(t);
        }
        t
    }
}

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    let m: String = msg.into();
    (code, Json(json!({"error": {"message": m, "type": "invalid_request_error", "param": null, "code": null}}))).into_response()
}

struct Prepared {
    ids: Vec<u32>,
    save_at: Option<usize>,
    max_new: usize,
    sampling: Sampling,
    tools: Vec<Value>,
    /// The prompt ends in <think> (generation starts in the reasoning).
    think: bool,
    /// Stop strings (content only).
    stop: Vec<String>,
    ctl: Control,
    media: Vec<(usize, vision::Image)>,
}

/// Image size bounds (pixels): Q4_IMAGE_MIN_PIXELS (default 65536, the checkpoint's), Q4_IMAGE_MAX_PIXELS (default
/// 1048576 = 1024 x 1024; the checkpoint allows 4096 x 4096, ~16K tokens per image).
fn image_pixels() -> (usize, usize) {
    let g = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    (g("Q4_IMAGE_MIN_PIXELS", 65536), g("Q4_IMAGE_MAX_PIXELS", 1 << 20))
}

/// The encoded bytes of an image content part: image_url (string or {url}) / image as a data: URL or bare base64.
/// Remote URLs are not fetched.
fn image_bytes(part: &Value) -> std::result::Result<Vec<u8>, String> {
    use base64::Engine as _;
    let url = match part.get("image_url").or_else(|| part.get("image")) {
        Some(Value::String(u)) => u.clone(),
        Some(v) => v.get("url").and_then(|u| u.as_str()).ok_or("image_url.url missing")?.to_string(),
        None => return Err("image part without image_url / image".into()),
    };
    let data = if let Some(rest) = url.strip_prefix("data:") {
        rest.split_once(";base64,").ok_or("only base64 data: URLs are supported")?.1.to_string()
    } else if url.starts_with("http://") || url.starts_with("https://") || url.starts_with("file:") {
        return Err("image URLs are not fetched: send the image as a data: URL (base64)".into());
    } else {
        url
    };
    base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| format!("image base64: {e}"))
}

/// The images of the messages in prompt order (the chat encoder renders each as one <|image_pad|>), preprocessed.
fn collect_images(msgs: &[Value]) -> std::result::Result<Vec<vision::Image>, String> {
    let (lo, hi) = image_pixels();
    let mut v = vec![];
    for m in msgs {
        for part in m.get("content").and_then(|c| c.as_array()).into_iter().flatten() {
            if matches!(part.get("type").and_then(|t| t.as_str()), Some("image" | "image_url")) {
                let img = vision::preprocess(&image_bytes(part)?, lo, hi).map_err(|e| format!("image: {e:#}"))?;
                v.push(img);
            }
        }
    }
    Ok(v)
}

/// Each <|image_pad|> of `ids` expanded to its image's token count; returns the new ids and the images' starts.
fn expand_pads(ids: &[u32], n: &[usize]) -> std::result::Result<(Vec<u32>, Vec<usize>), String> {
    let pad = tokenizer::IMAGE_PAD;
    let (mut out, mut starts) = (Vec::with_capacity(ids.len()), vec![]);
    for &t in ids {
        if t == pad {
            let k = *n.get(starts.len()).ok_or("more image placeholders than images")?;
            starts.push(out.len());
            out.extend(std::iter::repeat_n(pad, k));
        } else {
            out.push(t);
        }
    }
    if starts.len() != n.len() {
        return Err("image count does not match the prompt's placeholders".into());
    }
    Ok((out, starts))
}

/// logit_bias, presence / frequency / repetition penalties, logprobs / top_logprobs.
fn token_controls(b: &Value, ctl: &mut Control) -> std::result::Result<(), String> {
    if let Some(m) = b.get("logit_bias").and_then(|v| v.as_object()) {
        for (k, v) in m {
            let t: u32 = k.parse().map_err(|_| format!("logit_bias: bad token id {k}"))?;
            let x = v.as_f64().ok_or("logit_bias values must be numbers")?;
            if t >= tokenizer::FIRST_UNUSED || !(-100.0..=100.0).contains(&x) {
                return Err(format!("logit_bias: token {t} / bias {x} out of range"));
            }
            ctl.bias.push((t, x as f32));
        }
    }
    let f = |k: &str, d: f64| b.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
    ctl.presence = f("presence_penalty", 0.0);
    ctl.frequency = f("frequency_penalty", 0.0);
    ctl.repetition = f("repetition_penalty", 1.0);
    if ctl.repetition <= 0.0 {
        return Err("repetition_penalty must be > 0".into());
    }
    let lp = b.get("logprobs").and_then(|v| v.as_bool()).unwrap_or(false);
    let top = b.get("top_logprobs").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if top > 20 {
        return Err("top_logprobs must be <= 20".into());
    }
    if lp {
        ctl.logprobs = Some(top);
    }
    ctl.min_tokens = b.get("min_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    ctl.ignore_eos = b.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    Ok(())
}

/// The OpenAI chat logprobs entry of token t.
fn lp_entry(tok: &Tokenizer, t: u32, lp: &Lp) -> Value {
    let one = |t: u32, l: f32| {
        let bytes = tok.token_bytes(t);
        json!({"token": String::from_utf8_lossy(bytes), "logprob": l, "bytes": bytes})
    };
    let mut e = one(t, lp.lp);
    e["top_logprobs"] = Value::Array(lp.top.iter().map(|&(i, l)| one(i, l)).collect());
    e
}

/// response_format (plan §5.3): json_object / non-strict json_schema add an instruction (checked on the reply);
/// strict json_schema needs a grammar engine (P7) and is rejected.
fn json_instruction(b: &Value) -> std::result::Result<Option<String>, String> {
    let Some(rf) = b.get("response_format").filter(|v| !v.is_null()) else { return Ok(None) };
    match rf.get("type").and_then(|t| t.as_str()) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some("Respond with a single valid JSON object only, with no text before or after it.".into())),
        Some("json_schema") => {
            let js = rf.get("json_schema").ok_or("response_format.json_schema missing")?;
            if js.get("strict").and_then(|v| v.as_bool()) == Some(true) {
                return Err("response_format json_schema with strict: true is not supported yet".into());
            }
            let schema = js.get("schema").cloned().unwrap_or(Value::Null);
            Ok(Some(format!("Respond with a single valid JSON value only, with no text before or after it, matching this JSON schema:\n{schema}")))
        }
        _ => Err("response_format.type must be text, json_object or json_schema".into()),
    }
}

/// The reply checked against response_format: the content parses as JSON (fenced ```json blocks accepted).
fn json_ok(content: &str) -> bool {
    let t = content.trim();
    let t = t.strip_prefix("```json").or_else(|| t.strip_prefix("```")).map_or(t, |x| x.trim_end().trim_end_matches("```")).trim();
    serde_json::from_str::<Value>(t).is_ok()
}

fn prepare(app: &App, b: &Value) -> std::result::Result<Prepared, String> {
    let mut msgs: Vec<Value> = b["messages"].as_array().ok_or("messages must be an array")?.clone();
    if let Some(ins) = json_instruction(b)? {
        let at = msgs.iter().take_while(|m| matches!(m.get("role").and_then(|r| r.as_str()), Some("system" | "developer"))).count();
        msgs.insert(at, json!({"role": "system", "content": ins}));
    }
    let msgs = &msgs;
    let tools: Vec<Value> = b.get("tools").and_then(|t| t.as_array()).cloned().unwrap_or_default();
    let kw = b.get("chat_template_kwargs");
    let effort = b.get("reasoning_effort").and_then(|v| v.as_str()).map(|e| match e {
        "none" => "off",
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        x => x,
    });
    let enable = kw.and_then(|k| k.get("enable_thinking")).and_then(|v| v.as_bool());
    let opts = tokenizer::chat::EncodeOpts {
        add_generation_prompt: true,
        enable_thinking: enable,
        reasoning_effort: effort.map(|s| s.to_string()),
        preserve_thinking: kw.and_then(|k| k.get("preserve_thinking")).and_then(|v| v.as_bool()),
    };
    let tl = if tools.is_empty() { None } else { Some(&tools[..]) };
    // tool_choice / parallel_tool_calls (plan §5.3)
    let mut ctl = Control::default();
    match b.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(x)) if x == "auto" => {}
        Some(Value::String(x)) if x == "none" => ctl.no_tools = true,
        Some(Value::String(x)) if x == "required" => {
            if tools.is_empty() {
                return Err("tool_choice required needs tools".into());
            }
            ctl.require_call = true;
        }
        Some(v) => {
            let name = v.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).ok_or("tool_choice: auto, none, required or {type: function, function: {name}}")?;
            if !tools.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) == Some(name)) {
                return Err(format!("tool_choice: no tool named {name}"));
            }
            ctl.require_call = true;
            ctl.call_prefix = app.tok.encode_segment(&format!("\n<function={name}>\n"), false);
        }
    }
    ctl.single_call = b.get("parallel_tool_calls").and_then(|v| v.as_bool()) == Some(false) && !tools.is_empty() && !ctl.no_tools;
    let segs = tokenizer::chat::encode(msgs, tl, &opts)?;
    let ids = tokenizer::chat::to_ids(&app.tok, &segs);
    // images: one <|image_pad|> each in the encoding, expanded to the image's token count (P7)
    let images = collect_images(msgs)?;
    let counts: Vec<usize> = images.iter().map(|i| i.n_tokens()).collect();
    let (ids, starts) = expand_pads(&ids, &counts)?;
    // the next turn of this conversation repeats the prompt up to its generation prompt
    let base = tokenizer::chat::EncodeOpts { add_generation_prompt: false, ..opts };
    let save_at = tokenizer::chat::encode(msgs, tl, &base)
        .ok()
        .map(|s| tokenizer::chat::to_ids(&app.tok, &s))
        .and_then(|b| {
            let k = b.iter().filter(|&&t| t == tokenizer::IMAGE_PAD).count();
            expand_pads(&b, &counts[..k.min(counts.len())]).ok().map(|x| x.0)
        })
        .filter(|b| ids.starts_with(b))
        .map(|b| b.len());
    let media: Vec<(usize, vision::Image)> = starts.into_iter().zip(images).collect();
    let stop: Vec<String> = match b.get("stop") {
        Some(Value::String(x)) => vec![x.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => vec![],
    };
    if stop.len() > 4 || stop.iter().any(|x| x.is_empty()) {
        return Err("stop: at most 4 non-empty strings".into());
    }
    if ids.len() + 1 >= app.max_ctx {
        return Err(format!("context_length_exceeded: prompt has {} tokens, the context is {}", ids.len(), app.max_ctx));
    }
    let room = app.max_ctx - ids.len() - 1;
    let max_new = b.get("max_completion_tokens").or_else(|| b.get("max_tokens")).and_then(|v| v.as_u64()).map_or(room, |v| v as usize);
    if max_new > room {
        return Err(format!("context_length_exceeded: {} + {max_new} > {}", ids.len(), app.max_ctx));
    }
    let f = |k: &str, d: f64| b.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let sampling = Sampling {
        temperature: f("temperature", app.default_temperature) as f32,
        top_k: f("top_k", 20.0) as usize,
        top_p: f("top_p", 0.95) as f32,
        min_p: f("min_p", 0.0) as f32,
        seed: b.get("seed").and_then(|v| v.as_u64()).unwrap_or(0x9E3779B97F4A7C15),
    };
    let think = ids.last() == Some(&THINK);
    ctl.think = think;
    token_controls(b, &mut ctl)?;
    Ok(Prepared { ids, save_at, max_new: max_new.max(1), sampling, tools, think, stop, ctl, media })
}

/// Incremental view of the generated ids: which text is reasoning / content (outside tool calls), for streaming
/// and stop strings.
struct Scan {
    detok: tokenizer::Detok,
    in_reason: bool,
    in_call: bool,
    calls_seen: bool,
}

impl Scan {
    /// (is reasoning, text) of token t, if it adds visible text.
    fn push(&mut self, tok: &Tokenizer, t: u32) -> Option<(bool, String)> {
        match t {
            THINK_END => self.in_reason = false,
            TOOL_CALL => {
                self.in_call = true;
                self.calls_seen = true;
            }
            TOOL_CALL_END => self.in_call = false,
            _ if t >= tokenizer::NUM_BASE => {}
            _ => {
                let text = self.detok.push(tok, t);
                if !text.is_empty() && !self.in_call && !self.calls_seen {
                    return Some((self.in_reason, text));
                }
            }
        }
        None
    }
}

/// First stop-string hit in `content`: the byte offset where the content ends.
fn stop_hit(content: &str, stop: &[String]) -> Option<usize> {
    stop.iter().filter_map(|x| content.find(x.as_str())).min()
}

/// The assistant message of generated ids (parse_ids with the prompt's <think> prefilled).
fn message(app: &App, out_ids: &[u32], tools: &[Value], think: bool) -> (Value, bool) {
    let mut body = if think { vec![THINK] } else { vec![] };
    body.extend_from_slice(out_ids);
    if think && !body.contains(&THINK_END) {
        // cut inside the reasoning
        return (json!({"role": "assistant", "content": null, "reasoning_content": app.tok.decode(&body[1..])}), false);
    }
    match tokenizer::response::parse_ids(&app.tok, &body, tools) {
        Ok(p) => {
            let calls: Vec<Value> = p.tool_calls.iter().enumerate().map(|(i, c)| {
                json!({"id": format!("call_{:x}{i}", app.counter.fetch_add(1, Ordering::Relaxed)), "type": "function",
                       "function": {"name": c.name, "arguments": c.arguments_json()}})
            }).collect();
            let has = !calls.is_empty();
            let mut m = json!({"role": "assistant", "content": p.content, "reasoning_content": p.reasoning});
            if has {
                m["tool_calls"] = Value::Array(calls);
            }
            (m, has)
        }
        Err(_) => (json!({"role": "assistant", "content": app.tok.decode(out_ids)}), false),
    }
}

async fn chat(State(app): State<Arc<App>>, Json(b): Json<Value>) -> Response {
    if !app.ready.load(Ordering::Acquire) {
        return err(StatusCode::SERVICE_UNAVAILABLE, "model loading");
    }
    if b.get("n").and_then(|v| v.as_u64()).is_some_and(|n| n != 1) {
        return err(StatusCode::BAD_REQUEST, "n must be 1");
    }
    let Prepared { ids, save_at, max_new, sampling, tools, think, stop, ctl, media } = match prepare(&app, &b) {
        Ok(x) => x,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let prompt_len = ids.len();
    let want_lp = ctl.logprobs.is_some();
    let json_rf = matches!(b.get("response_format").and_then(|r| r.get("type")).and_then(|t| t.as_str()), Some("json_object" | "json_schema"));
    let mut rx = match submit(&app, Job { ids, save_at, max_new, sampling, ctl, media, tx: tokio::sync::mpsc::unbounded_channel().0 }) {
        Ok(rx) => rx,
        Err(r) => return r,
    };
    let id = format!("chatcmpl-{:x}", app.counter.fetch_add(1, Ordering::Relaxed));
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let model = app.name.clone();
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let usage_chunk = b.get("stream_options").and_then(|s| s.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
    if !stream {
        let mut out_ids = vec![];
        let (mut pt, mut cached, mut length) = (prompt_len, 0, false);
        let mut scan = Scan { detok: Default::default(), in_reason: think, in_call: false, calls_seen: false };
        let mut content = String::new();
        let mut cut = None;
        let mut lps = vec![];
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Token(t, lp) => {
                    out_ids.push(t);
                    if let Some(lp) = lp {
                        lps.push(lp_entry(&app.tok, t, &lp));
                    }
                    if let Some((false, text)) = scan.push(&app.tok, t) {
                        content.push_str(&text);
                        if let Some(c) = stop_hit(&content, &stop) {
                            cut = Some(c);
                            break; // dropping rx ends the generation
                        }
                    }
                }
                Ev::Done { prompt, cached: c, length: l } => {
                    pt = prompt;
                    cached = c;
                    length = l;
                }
                Ev::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            }
        }
        let (mut msg, calls) = message(&app, &out_ids, &tools, think);
        if let Some(c) = cut {
            msg["content"] = json!(content[..c]);
        }
        let finish = if calls { "tool_calls" } else if cut.is_none() && length && !out_ids.contains(&IM_END) { "length" } else { "stop" };
        let reasoning_tokens = out_ids.iter().position(|&t| t == THINK_END).map_or(if think { out_ids.len() } else { 0 }, |p| p);
        if json_rf && finish == "stop" && !json_ok(msg["content"].as_str().unwrap_or("")) {
            return err(StatusCode::INTERNAL_SERVER_ERROR, "response_format: the reply is not valid JSON");
        }
        let logprobs = if want_lp { json!({"content": lps}) } else { Value::Null };
        return Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model, "system_fingerprint": fingerprint(),
            "choices": [{"index": 0, "message": msg, "logprobs": logprobs, "finish_reason": finish}],
            "usage": {"prompt_tokens": pt, "completion_tokens": out_ids.len(), "total_tokens": pt + out_ids.len(),
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                      "prompt_tokens_details": {"cached_tokens": cached}}})).into_response();
    }
    // streaming: reasoning / content deltas as text arrives; each tool call when its </tool_call> arrives
    let app2 = app.clone();
    let s = async_stream(move |yield_| async move {
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        };
        let mut alive = yield_(chunk(json!({"role": "assistant", "content": ""}), None).to_string());
        let mut out_ids: Vec<u32> = vec![];
        let mut scan = Scan { detok: Default::default(), in_reason: think, in_call: false, calls_seen: false };
        let mut ncalls = 0usize;
        let (mut pt, mut cached, mut length) = (prompt_len, 0, false);
        // content not yet sent: the last (longest stop - 1) bytes are held back until no stop string can start there
        let hold = stop.iter().map(|x| x.len()).max().unwrap_or(1) - 1;
        let (mut content, mut sent) = (String::new(), 0usize);
        let mut hit = false;
        while alive {
            let Some(ev) = rx.recv().await else { break };
            match ev {
                Ev::Token(t, lp) => {
                    out_ids.push(t);
                    if let Some(lp) = lp {
                        let mut ch = chunk(json!({}), None);
                        ch["choices"][0]["logprobs"] = json!({"content": [lp_entry(&app2.tok, t, &lp)]});
                        alive &= yield_(ch.to_string());
                    }
                    if t == TOOL_CALL_END {
                        let (m, _) = message(&app2, &out_ids, &tools, think);
                        if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_array()) {
                            for c in &calls[ncalls.min(calls.len())..] {
                                let mut c = c.clone();
                                c["index"] = json!(ncalls);
                                alive &= yield_(chunk(json!({"tool_calls": [c]}), None).to_string());
                                ncalls += 1;
                            }
                        }
                    }
                    match scan.push(&app2.tok, t) {
                        Some((true, text)) => alive &= yield_(chunk(json!({"reasoning_content": text}), None).to_string()),
                        Some((false, text)) => {
                            content.push_str(&text);
                            let mut end = content.len().saturating_sub(hold);
                            if let Some(c) = stop_hit(&content, &stop) {
                                end = c;
                                hit = true;
                            }
                            while !content.is_char_boundary(end) {
                                end -= 1;
                            }
                            if end > sent {
                                alive &= yield_(chunk(json!({"content": content[sent..end]}), None).to_string());
                                sent = end;
                            }
                            if hit {
                                break; // dropping rx ends the generation
                            }
                        }
                        None => {}
                    }
                }
                Ev::Done { prompt, cached: c, length: l } => {
                    pt = prompt;
                    cached = c;
                    length = l;
                }
                Ev::Error(e) => {
                    yield_(json!({"error": {"message": e}}).to_string());
                    return;
                }
            }
        }
        if !alive {
            return; // client gone: rx drops here, the engine stops at its next token
        }
        if !hit && content.len() > sent {
            yield_(chunk(json!({"content": content[sent..]}), None).to_string());
        }
        let finish = if ncalls > 0 { "tool_calls" } else if !hit && length && !out_ids.contains(&IM_END) { "length" } else { "stop" };
        yield_(chunk(json!({}), Some(finish)).to_string());
        if usage_chunk {
            yield_(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
                          "usage": {"prompt_tokens": pt, "completion_tokens": out_ids.len(), "total_tokens": pt + out_ids.len(),
                                    "prompt_tokens_details": {"cached_tokens": cached}}}).to_string());
        }
        yield_("[DONE]".to_string());
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

/// Queues a job (429 when Q4_MAX_QUEUE requests are already queued or running); returns its event receiver.
fn submit(app: &App, mut job: Job) -> std::result::Result<tokio::sync::mpsc::UnboundedReceiver<Ev>, Response> {
    let limit: usize = std::env::var("Q4_MAX_QUEUE").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    if app.pending.fetch_add(1, Ordering::AcqRel) >= limit {
        app.pending.fetch_sub(1, Ordering::AcqRel);
        let mut r = err(StatusCode::TOO_MANY_REQUESTS, "server busy: request queue full");
        r.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("1"));
        return Err(r);
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    job.tx = tx;
    if app.jobs.lock().unwrap().send(job).is_err() {
        app.pending.fetch_sub(1, Ordering::AcqRel);
        return Err(err(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped"));
    }
    Ok(rx)
}

/// POST /v1/completions (plan §5.4): raw prompt (string or token ids), no chat template; text, stop strings,
/// logit_bias / penalties, streaming. echo / suffix / best_of > 1 / n > 1 / batch prompts are rejected.
async fn completions(State(app): State<Arc<App>>, Json(b): Json<Value>) -> Response {
    if !app.ready.load(Ordering::Acquire) {
        return err(StatusCode::SERVICE_UNAVAILABLE, "model loading");
    }
    if b.get("echo").and_then(|v| v.as_bool()) == Some(true) || b.get("suffix").is_some_and(|v| !v.is_null())
        || b.get("best_of").and_then(|v| v.as_u64()).is_some_and(|n| n > 1) || b.get("n").and_then(|v| v.as_u64()).is_some_and(|n| n != 1) {
        return err(StatusCode::BAD_REQUEST, "echo, suffix, best_of > 1 and n > 1 are not supported");
    }
    let ids: Vec<u32> = match b.get("prompt") {
        Some(Value::String(x)) => app.tok.encode_segment(x, false),
        Some(Value::Array(a)) if a.iter().all(|v| v.is_u64()) => a.iter().map(|v| v.as_u64().unwrap() as u32).collect(),
        _ => return err(StatusCode::BAD_REQUEST, "prompt must be a string or an array of token ids (no batches)"),
    };
    if ids.is_empty() || ids.iter().any(|&t| t >= tokenizer::FIRST_UNUSED) {
        return err(StatusCode::BAD_REQUEST, "empty prompt or token id out of range");
    }
    if ids.len() + 1 >= app.max_ctx {
        return err(StatusCode::BAD_REQUEST, format!("context_length_exceeded: prompt has {} tokens", ids.len()));
    }
    let room = app.max_ctx - ids.len() - 1;
    let max_new = b.get("max_tokens").and_then(|v| v.as_u64()).map_or(16, |v| v as usize).clamp(1, room);
    let stop: Vec<String> = match b.get("stop") {
        Some(Value::String(x)) => vec![x.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => vec![],
    };
    let f = |k: &str, d: f64| b.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let sampling = Sampling {
        temperature: f("temperature", app.default_temperature) as f32,
        top_k: f("top_k", 20.0) as usize,
        top_p: f("top_p", 0.95) as f32,
        min_p: f("min_p", 0.0) as f32,
        seed: b.get("seed").and_then(|v| v.as_u64()).unwrap_or(0x9E3779B97F4A7C15),
    };
    let mut ctl = Control::default();
    if let Err(e) = token_controls(&b, &mut ctl) {
        return err(StatusCode::BAD_REQUEST, e);
    }
    ctl.logprobs = None; // legacy completions logprobs are not supported
    let prompt_len = ids.len();
    let mut rx = match submit(&app, Job { ids, save_at: None, max_new, sampling, ctl, media: vec![], tx: tokio::sync::mpsc::unbounded_channel().0 }) {
        Ok(rx) => rx,
        Err(r) => return r,
    };
    let id = format!("cmpl-{:x}", app.counter.fetch_add(1, Ordering::Relaxed));
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let model = app.name.clone();
    let stream = b.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let app2 = app.clone();
    let mut raw = raw_stream_of(move |yield_: Box<dyn Fn(String) -> bool + Send + Sync>| async move {
        let mut detok = tokenizer::Detok::default();
        let (mut text, mut sent, mut n, mut hit, mut length, mut cached) = (String::new(), 0usize, 0usize, false, false, 0);
        let hold = stop.iter().map(|x| x.len()).max().unwrap_or(1) - 1;
        let chunk = |t: &str, finish: Option<&str>| json!({"id": id, "object": "text_completion", "created": created, "model": model,
                                                           "choices": [{"index": 0, "text": t, "logprobs": null, "finish_reason": finish}]});
        let mut alive = true;
        while alive {
            let Some(ev) = rx.recv().await else { break };
            match ev {
                Ev::Token(t, _) => {
                    n += 1;
                    if t >= tokenizer::NUM_BASE {
                        continue;
                    }
                    text.push_str(&detok.push(&app2.tok, t));
                    let mut end = text.len().saturating_sub(hold);
                    if let Some(c) = stop_hit(&text, &stop) {
                        end = c;
                        hit = true;
                    }
                    while !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    if stream && end > sent {
                        alive &= yield_(chunk(&text[sent..end], None).to_string());
                        sent = end;
                    }
                    if hit {
                        text.truncate(end);
                        break;
                    }
                }
                Ev::Done { cached: c, length: l, .. } => {
                    cached = c;
                    length = l;
                }
                Ev::Error(e) => {
                    yield_(json!({"error": {"message": e}}).to_string());
                    return;
                }
            }
        }
        if !alive {
            return;
        }
        let finish = if !hit && length { "length" } else { "stop" };
        let usage = json!({"prompt_tokens": prompt_len, "completion_tokens": n, "total_tokens": prompt_len + n, "prompt_tokens_details": {"cached_tokens": cached}});
        if stream {
            if text.len() > sent {
                yield_(chunk(&text[sent..], None).to_string());
            }
            let mut last = chunk("", Some(finish));
            last["usage"] = usage;
            yield_(last.to_string());
            yield_("[DONE]".to_string());
        } else {
            let mut r = chunk(&text, Some(finish));
            r["usage"] = usage;
            yield_(r.to_string());
        }
    });
    if stream {
        let s = futures::StreamExt::map(raw, |d| Ok::<_, std::convert::Infallible>(Event::default().data(d)));
        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
    }
    // non-streaming: the producer yields exactly one JSON document
    match futures::StreamExt::next(&mut raw).await {
        Some(doc) => match serde_json::from_str::<Value>(&doc) {
            Ok(v) if v.get("error").is_some() => err(StatusCode::INTERNAL_SERVER_ERROR, v["error"]["message"].as_str().unwrap_or("error").to_string()),
            Ok(v) => Json(v).into_response(),
            Err(_) => err(StatusCode::INTERNAL_SERVER_ERROR, "bad response"),
        },
        None => err(StatusCode::INTERNAL_SERVER_ERROR, "no response"),
    }
}

/// A stream of SSE events produced by an async producer calling `yield_(data)`, which returns false once the
/// client is gone (the response stream was dropped).
fn async_stream<F, Fut>(f: F) -> impl futures::Stream<Item = std::result::Result<Event, std::convert::Infallible>>
where
    F: FnOnce(Box<dyn Fn(String) -> bool + Send + Sync>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    futures::StreamExt::map(raw_stream_of(f), |d| Ok(Event::default().data(d)))
}

/// The producer's strings as a stream.
fn raw_stream_of<F, Fut>(f: F) -> tokio_stream::wrappers::UnboundedReceiverStream<String>
where
    F: FnOnce(Box<dyn Fn(String) -> bool + Send + Sync>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let fut = f(Box::new(move |s| tx.send(s).is_ok()));
    tokio::spawn(fut);
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.name, "object": "model", "owned_by": "q4rt", "max_model_len": app.max_ctx}]}))
}

/// Scheduler state: slots, queue, the prompt in prefill, running requests, recent step times and the aggregate rate.
async fn metrics(State(app): State<Arc<App>>) -> Json<Value> {
    let m = app.metrics.lock().unwrap();
    let busy = m.running.len() + m.prefill.is_some() as usize;
    let (ms, toks): (f64, usize) = m.steps.iter().fold((0.0, 0), |a, s| (a.0 + s.0, a.1 + s.2));
    Json(json!({
        "slots": m.slots, "busy": busy, "waiting": m.waiting,
        "prefill": m.prefill.map(|(s, c)| json!({"slot": s, "chunks_left": c})),
        "running": m.running.iter().map(|r| json!({"slot": r.0, "prompt": r.1, "produced": r.2, "cached": r.3, "greedy": r.4})).collect::<Vec<_>>(),
        "step_ms": m.steps.iter().map(|s| (s.0 * 10.0).round() / 10.0).collect::<Vec<_>>(),
        "step_rows": m.steps.iter().map(|s| s.1).collect::<Vec<_>>(),
        "tok_s": if ms > 0.0 { (toks as f64 / ms * 1e4).round() / 10.0 } else { 0.0 },
        "requests_total": m.requests_total, "tokens_total": m.tokens_total,
        "uptime_s": app.started.elapsed().as_secs(), "model": app.name,
        "offload": offload_summary(&app),
    }))
}

/// MoE offload totals for /v1/metrics (cumulative counts: a monitor derives rates from two samples); null without it.
fn offload_summary(app: &App) -> Value {
    let Some(h) = app.offload.lock().unwrap().clone() else { return Value::Null };
    let s = h.lock().unwrap();
    let gb = |b: u64| (b as f64 / 1e7).round() / 100.0;
    json!({
        "uses": {"t0": s.stats.t0, "t1": s.stats.t1, "prefetched": s.stats.pf_hit, "disk": s.stats.miss},
        "prefetch_reads": s.stats.prefetched, "stall_s": (s.stats.stall_s * 1e3).round() / 1e3,
        "layers": s.layers, "experts": s.experts, "t0_per_layer": s.t0_per_layer, "heat_ranked": s.heat_ranked,
        "t1_slots": s.t1_slots, "t1_used": s.t1_used,
        "t0_gb": gb(s.t0_bytes), "t1_gb": gb(s.t1_bytes), "budget_gb": gb(s.budget), "allocated_gb": gb(s.allocated),
    })
}

/// GET /v1/metrics/experts: per layer the uses of every expert since the start and where it is now (0 T0 on the GPU
/// side, 1 T1 cache, 2 disk), and the layer's uses by tier [t0, t1, prefetched, disk].
async fn metrics_experts(State(app): State<Arc<App>>) -> Response {
    let Some(h) = app.offload.lock().unwrap().clone() else { return err(StatusCode::NOT_FOUND, "the MoE offload is off") };
    let s = h.lock().unwrap().clone();
    let ne = s.experts.max(1);
    Json(json!({
        "layers": s.layers, "experts": s.experts,
        "counts": s.counts.chunks(ne).collect::<Vec<_>>(),
        "tiers": s.tiers.chunks(ne).collect::<Vec<_>>(),
        "layer_uses": s.layer_stats,
    }))
    .into_response()
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.ready.load(Ordering::Acquire) { (StatusCode::OK, "ok").into_response() } else { err(StatusCode::SERVICE_UNAVAILABLE, "loading") }
}

/// Build version and checkpoint, e.g. "q4rt-0.1.0-Qwen4-35B-A3B-MXFP8-AutoRound" (set by serve()).
static FP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
fn fingerprint() -> String {
    FP.get().cloned().unwrap_or_else(|| format!("q4rt-{}", env!("CARGO_PKG_VERSION")))
}

async fn detokenize(State(app): State<Arc<App>>, Json(b): Json<Value>) -> Response {
    match b.get("tokens").and_then(|v| v.as_array()) {
        Some(a) if a.iter().all(|v| v.as_u64().is_some_and(|t| t < tokenizer::VOCAB as u64)) => {
            let ids: Vec<u32> = a.iter().map(|v| v.as_u64().unwrap() as u32).collect();
            Json(json!({"prompt": app.tok.decode(&ids)})).into_response()
        }
        _ => err(StatusCode::BAD_REQUEST, "tokens must be an array of token ids"),
    }
}

async fn tokenize(State(app): State<Arc<App>>, Json(b): Json<Value>) -> Response {
    if b.get("messages").is_some() {
        return match prepare(&app, &b) {
            Ok(p) => Json(json!({"count": p.ids.len(), "tokens": p.ids})).into_response(),
            Err(e) => err(StatusCode::BAD_REQUEST, e),
        };
    }
    let text = b.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let ids = app.tok.encode_segment(text, false);
    Json(json!({"count": ids.len(), "tokens": ids})).into_response()
}

pub fn serve(mut o: ServeOpts) -> Result<()> {
    if std::env::var("Q4_OFFLOAD").is_ok_and(|v| v == "1") {
        // chunks over 1024 tokens do not fit a 16.5 GiB GPU budget next to T0
        o.prefill = o.prefill.min(1024);
    }
    if o.slots > 1 {
        // per-slot context from the KV pool (8 GB for checkpoints over 64 GB, else 12 GB, or --kv-pool-gb)
        let m = model::ModelDesc::load(&o.model)?;
        let ck_bytes: u64 = std::fs::read_dir(&o.model)?.filter_map(|e| e.ok()).filter(|e| e.path().extension().is_some_and(|x| x == "safetensors")).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum();
        let gb = if o.kv_pool_gb > 0.0 { o.kv_pool_gb } else if ck_bytes > 64_000_000_000 { 8.0 } else { 12.0 };
        let per = runtime::engine::Engine::kv_bytes_per_pos(&m);
        let ctx = ((gb * 1e9) as usize / o.slots / per) / 1024 * 1024;
        anyhow::ensure!(ctx >= 4096, "KV pool {gb} GB too small for {} slots", o.slots);
        o.max_ctx = o.max_ctx.min(ctx);
        eprintln!("{} sequence slots, KV pool {gb} GB: {} positions per slot", o.slots, o.max_ctx);
    }
    let tok = Tokenizer::load(&o.model)?;
    let ck = o.model.canonicalize().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
    let _ = FP.set(format!("q4rt-{}-{ck}", env!("CARGO_PKG_VERSION")));
    let (jtx, jrx) = std::sync::mpsc::channel::<Job>();
    let app = Arc::new(App {
        jobs: std::sync::Mutex::new(jtx),
        tok,
        max_ctx: o.max_ctx,
        name: o.served_name.clone(),
        default_temperature: o.default_temperature,
        ready: std::sync::atomic::AtomicBool::new(false),
        counter: AtomicU64::new(1),
        pending: std::sync::atomic::AtomicUsize::new(0),
        metrics: std::sync::Mutex::new(Metrics { slots: o.slots.max(1), ..Default::default() }),
        started: std::time::Instant::now(),
        offload: Default::default(),
    });
    let addr = format!("{}:{}", o.host, o.port);
    let app_e = app.clone();
    std::thread::Builder::new().name("engine".into()).spawn(move || {
        if let Err(e) = engine_thread(o, jrx, app_e) {
            eprintln!("engine thread failed: {e:#}");
            std::process::exit(1);
        }
    })?;
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let router = Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(completions))
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/models", get(models))
            .route("/v1/metrics", get(metrics))
            .route("/v1/metrics/experts", get(metrics_experts))
            .route("/health", get(health))
            .route("/tokenize", post(tokenize))
            .route("/detokenize", post(detokenize))
            .with_state(app);
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        eprintln!("listening on http://{addr}");
        axum::serve(listener, router).await?;
        Ok(())
    })
}
