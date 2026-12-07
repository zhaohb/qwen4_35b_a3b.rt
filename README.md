# qwen4_35b_a3b.rt

English | [中文](README_zh.md)

**qwen4_35b_a3b.rt** is an inference engine written specifically for **Qwen4-35B-A3B** on the Intel Panther Lake (Xe3) integrated GPU.

- **Implementation:** Rust + Level Zero + OpenCL C kernels, compiled offline with ocloc.
- **Weights stay in GPU-visible shared memory:** no MoE offload.
- **Whole-step replay:** the entire decode step is recorded once into a command list and replayed every step, similar to CUDA Graph.
- **CPU assist:** the CPU computes part of the weight rows to add bandwidth on top of the GPU's read path.
- **Serving:** an OpenAI / Anthropic compatible HTTP server with tool calls, reasoning content, image input, MTP speculative decoding, prefix cache and 8-way continuous batching.

Two checkpoints are supported:

| Model | Quantization | Notes |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | Routed experts and the PLE table in MXFP8 (E4M3 + E8M0, auto-round RTN), everything else BF16 | Main baseline; outputs pass the golden gate (judged against transformers 5.26 in fp32) |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | Routed experts in GPTQ int4 (group 128); MTP experts and the PLE table BF16; everything else BF16 | Faster; outputs agree with FP8 in meaning, not guaranteed word for word |

Both are quantized from the original [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Put the downloaded model next to the repository, e.g. `../Qwen4-35B-A3B-GPTQ-Int4`.

The engine never changes weight precision, with one exception: the lm_head is quantized to int8 at load time, per row with one fp32 scale.

---

## Hardware and software requirements

| Item | Requirement |
|---|---|
| GPU | **An Intel Panther Lake (Xe3) integrated GPU**: kernels are compiled with `ocloc -device ptl` and use bf16/fp16 DPAS and 2D block IO; other GPUs are untested |
| CPU | The CPU split (`--split`) uses AVX2; fewer cores or less memory bandwidth means a smaller split gain |
| Memory | int4 needs about 33 GB for the GPU (weights 24.9 GB + 8-slot KV 8 GB); the PLE table needs about 41 GB more of page cache to reach the speeds below. Memory bandwidth directly sets decode speed |
| OS | Linux with an xe driver that supports the PTL iGPU |
| GPU software | Level Zero headers and loader, and an ocloc that supports `-device ptl` |
| Toolchain | Rust, pinned by `rust-toolchain.toml` and installed by rustup automatically; crate versions are locked in `Cargo.lock` |

---

## Best measured performance

Single request with `--split` (CPU+GPU split).

### Decode (time per token)

| Case | int4 | FP8 |
|---|---:|---:|
| Plain decode (short context) | **40.3 ms (24.8 tok/s)** | 45.0 ms (22.2 tok/s) |
| Plain decode (1K context) | 41.0 ms | 45.6 ms |
| MTP k=2: code (Rust, 300 tokens) | **24.2 ms (41 tok/s)**; best run 23.1 ms | 27.5 ms |
| MTP k=2: English prose | 31.1 ms | 34.2 ms |
| MTP k=2: Chinese | 32.3 ms | 34.8 ms |

- **MTP does not change the output:** it is identical, token for token, to plain greedy decode.

### Prefill (TTFT)

| Prompt length | int4 | FP8 |
|---|---:|---:|
| 1.2K tokens | 0.85 s | 0.90 s |
| 4.9K tokens | 3.40 s | **3.37 s** |
| 14.6K tokens | 10.06 s | **9.88 s** |

### Concurrency (`--slots 8`, int4, GPU only)

| Concurrent requests | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Time per step | 47.0 ms | 54.1 ms | 67.8 ms | 95.6 ms |
| Aggregate throughput | 21.3 tok/s | 36.9 tok/s | 59.0 tok/s | **82.8 tok/s (3.9× one slot)** |

- **A single request uses MTP:** when only one request is left, the server switches back to MTP, about 35–41 tok/s.
- **FP8 with 8 slots:** 64.0 tok/s aggregate.

### Memory and other numbers

| Item | Value |
|---|---|
| GPU-resident weights | int4 **24.9 GB**, FP8 40.7 GB (the PLE n-gram table stays in the files' page cache and the CPU fetches its rows) |
| Context | 64K by default; up to 1M with 8-bit KV (`Q4_KV8=1`), where decode on a short prompt is still 45.2 ms (FP8) |
| Vision tower | 0.20 s for a 640×480 image; image embeddings match transformers with cosine 0.9993 |

---

## Build

Requires the Level Zero headers and loader, ocloc (the build compiles the kernels with `ocloc -device ptl`) and libclang (for bindgen).

Tested with (not minimum requirements): Level Zero loader 1.28.2, compute-runtime / ocloc 26.14, IGC 2.32.7,
libclang 21, Rust 1.100.1 (pinned by `rust-toolchain.toml`).

```bash
cd qwen4_35b_a3b.rt
~/.cargo/bin/cargo build --release        # produces target/release/q4rt
```

Kernels are cached by content, with the ocloc / IGC version in the cache key. The first build compiles every kernel variant and takes a while.

---

## Quick start

### Start the server (recommended settings)

```bash
# before a restart, clean up old processes and the page cache
pkill -x q4rt; sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'

./target/release/q4rt serve ../Qwen4-35B-A3B-GPTQ-Int4 \
    --port 8011 --split --slots 8 --mtp 2 --default-temperature 0
```

- **Startup:** loading takes about 26 s (int4), then the log prints `ready: ...`. The PLE table is read into the page cache in the background, about 20–30 s.
- **`--default-temperature 0`:** a request without a temperature is treated as greedy, which is what MTP needs. Many agent clients send no temperature, and the model's default of 1.0 would keep them off MTP.
- **FP8 model:** change the path to `../Qwen4-35B-A3B-MXFP8-AutoRound`.

`serve` options:

| Option | Default | Description |
|---|---|---|
| `--port` / `--host` | 8000 / 0.0.0.0 | Listen address |
| `--max-ctx` | 65536 | Maximum context (with several slots, the KV pool is split evenly across them) |
| `--prefill` | 2048 | Prefill chunk size in tokens |
| `--mtp` | 2 | MTP drafts per verify step for greedy requests; 0 = off |
| `--split` | off | CPU+GPU split; recommended |
| `--slots` | 1 | Concurrent sequences, up to 8 |
| `--kv-pool-gb` | 0 (auto) | KV pool for the slots: 8 GB for int4, 12 GB for FP8 by default |
| `--default-temperature` | 1.0 | Temperature for requests that set none; 0 lets them use MTP |
| `--served-name` | qwen4-35b-a3b | Model name reported by `/v1/models` |

### Calling the server

```bash
curl http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a heap sort in Python"}],
  "temperature": 0, "stream": true
}'
```

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat: SSE streaming, tool calls, `tool_choice`, reasoning content (`reasoning_content`), images (`image_url` data URLs), logprobs, the usual sampling parameters |
| `POST /v1/completions` | Text completion; the prompt can be a string or an array of token ids |
| `POST /v1/messages` | Anthropic Messages API with thinking / tool_use / image blocks |
| `GET /v1/models`, `GET /health` | Model list; health check (503 while loading) |
| `GET /v1/metrics` | Scheduler state: slots, queue, prefill progress, the last 64 step times, tok/s |
| `POST /tokenize`, `POST /detokenize` | Tokenize and detokenize (also accepts `messages`) |

- **Reasoning effort:** set `reasoning_effort` (none / low / medium / high / xhigh), or `chat_template_kwargs.enable_thinking=false`.
- **When MTP is used:** only for greedy requests (temperature 0) while a single request is running; with several concurrent requests every slot uses plain decode.

### Command line

```bash
# one greedy generation, prints ms/token
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128 --split

# long prompt with chunked prefill and MTP
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300 --prefill 2048 --mtp 2 --split

# hardware probes (launch gaps, bandwidth, fences, ...)
./target/release/q4rt probe all
```

### Desktop client: Q4RT Studio

`studio/` holds the companion desktop app, built with Tauri 2 + React, with the DeepSeek Harness (dsh) agent built in. It offers chat, an agent mode, a monitor panel (reading `/v1/metrics`) and a skills page. The server address is set in the settings (an OpenAI-compatible URL such as `http://<server>:8011/v1`).

- **Windows:** the one-click installer `Q4RT-Studio-OneClick-windows-x64.exe` installs silently and starts the app on a double-click, without admin rights.
- **Linux:** AppImage / deb, plus `install-linux.sh`. The Linux build is packaged but not yet tested at runtime.
- **Building the installers:** Studio's build script produces them (`npm run build` under `app/desktop`; the Linux build runs in docker).

See `studio/README.md` for build and install instructions.

---

## Accuracy regression (golden)

`golden/` holds reference outputs of transformers 5.26 for 21 prompts (code, Chinese / Japanese / Korean, math, SQL, a long system prompt, multi-turn, tool calls):

- `*.bf16.json`: the transformers bf16 run: prompt ids, generated ids and the top-5 logits of every step;
- `*.fp32.json`: the same token sequence judged in fp32, used as the ground truth.

Run the check on the FP8 checkpoint (the oracle was generated from it). The engine follows the reference tokens step by step (teacher forcing) and prints one JSON line per prompt:

```bash
./target/release/q4rt decode ../Qwen4-35B-A3B-MXFP8-AutoRound --golden golden/*.bf16.json > golden.jsonl
# add --prefill 2048 to check the chunked prefill path, --split for the CPU+GPU split

python3 - <<'EOF'
import json
r = [json.loads(l) for l in open("golden.jsonl")]
print("steps", sum(x["steps"] for x in r), "wrong", sum(x["wrong"] for x in r), "undetermined", sum(x["undetermined"] for x in r))
for k in ("engine_vs_fp32", "transformers_bf16_vs_fp32"):
    v = [x["top5_logit_abs_dev"][k]["mean"] for x in r]
    print(k, "mean", round(sum(v) / len(v), 4))
EOF
```

**Pass criteria:**
- **Flips:** `wrong` over all 928 steps ≤ 34, i.e. 1.1 × the flips of transformers bf16 itself against fp32. A step where the engine picks the oracle's second token on a near tie is counted as `undetermined`, not wrong.
- **Logit deviation:** the engine's top-5 deviation from fp32 (`engine_vs_fp32`) is at most 1.1 × that of transformers bf16 (`transformers_bf16_vs_fp32`).

Run it after any change to kernels or numerics. For speed-only changes, comparing output hashes against the previous build is usually enough.

**Regenerating the golden set** (only needed when the prompts change; it runs the 35B model on the CPU and takes minutes to tens of minutes per prompt):

```bash
tools/oracle/setup_venv.sh                       # venv with transformers 5.26.0 + torch-cpu (set https_proxy first if needed)
VENV=../oracle-venv/bin/python
$VENV tools/oracle/qwen4_oracle.py selfcheck ../Qwen4-35B-A3B-MXFP8-AutoRound          # streamed oracle == native transformers
$VENV tools/oracle/qwen4_oracle.py golden ../Qwen4-35B-A3B-MXFP8-AutoRound golden --dtype bf16 --set small   # and --set big
$VENV tools/oracle/qwen4_oracle.py judge  ../Qwen4-35B-A3B-MXFP8-AutoRound golden      # fp32 judge -> *.fp32.json
```

`tools/oracle/` also has parity checks for the tokenizer, the chat encoder and the response parser (`tok_parity.py`, `chat_parity.py`, `parse_parity.py`) against the model's own Python reference.

---

## Environment variables

| Variable | Description |
|---|---|
| `Q4_KV8=1` | 8-bit KV (Q8_0): half the KV memory, allows 1M contexts |
| `Q4_PLE_MMAP=0` | Put the PLE table in GPU memory (by default it stays in the files and the CPU fetches rows) |
| `Q4_PLE_PREFETCH=0` | Do not read the PLE table into the page cache in the background after startup |
| `Q4_HANG_PROBE=1` | Hang diagnosis: if a prefill has not finished after 60 s, print the unfinished kernel and exit |
| `Q4_FENCE_TIMEOUT_S` | Fence wait timeout, 60 s by default |
| `Q4_MAX_QUEUE` | Queue limit, 16 by default; beyond it requests get 429 |
| `Q4_PF_DECODE_SHARE` | With several slots, the share of time given to decode after each prefill chunk, 0.5 by default |
| `Q4_SCHED_LOG=1` | Print the scheduler log |
| `Q4_CKPT_SLOTS` / `Q4_CKPT_EVERY` | Prefix cache checkpoint slots (4 by default) and interval (16384 tokens by default) |
| `Q4_MTP_POLICY=0` | Turn off the speculative step policy (which picks the number of drafts from calibrated acceptance chances) |
| `Q4_DRAFT_VOCAB=n` | Fix the draft vocabulary size (by default it switches between 32768 and 131072 automatically) |
| `Q4_LOOKUP=0` / `Q4_LOOKUP_N` | Turn off prompt-lookup drafts / set the match length (3 by default) |
