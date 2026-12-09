# qwen4_35b_a3b.rt

English | [中文](README_zh.md)

**qwen4_35b_a3b.rt** is an inference engine written specifically for **Qwen4-35B-A3B** on the Intel Panther Lake (Xe3) integrated GPU.

- **Implementation:** Rust + Level Zero + OpenCL C kernels: one set of sources, compiled offline with ocloc on Linux and by the driver's OpenCL compiler on Windows.
- **Two platforms:** on Windows 11 laptops the int4 model runs with **MoE offload**: the hottest routed experts stay on the GPU and the rest stream from an NVMe expert file ([Windows 11 (MoE offload)](#windows-11-moe-offload)). On Linux every weight stays in GPU-visible shared memory.
- **Whole-step replay:** the entire decode step is recorded once into a command list and replayed every step, similar to CUDA Graph.
- **CPU assist:** the CPU computes part of the weight rows to add bandwidth on top of the GPU's read path.
- **Serving:** an OpenAI / Anthropic compatible HTTP server with tool calls, reasoning content, image input, MTP speculative decoding, prefix cache and 8-way continuous batching.

![Q4RT Studio with qwen4_35b_a3b.rt on Windows 11](assets/qwen4_35b_a3b_rust.gif)

*Q4RT Studio with qwen4_35b_a3b.rt on a Windows 11 laptop (Arc B390, int4 with MoE offload).*

Two checkpoints are supported:

| Model | Quantization | Notes |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | Routed experts and the PLE table in MXFP8 (E4M3 + E8M0, auto-round RTN), everything else BF16 | Main baseline; outputs pass the golden gate (judged against transformers 5.26 in fp32) |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | Routed experts in GPTQ int4 (group 128; newer revisions use group 32, which the MoE offload path supports); MTP experts and the PLE table BF16; everything else BF16 | Faster; outputs agree with FP8 in meaning, not guaranteed word for word |

Both are quantized from the original [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Put the downloaded model next to the repository, e.g. `../Qwen4-35B-A3B-GPTQ-Int4`.

The engine never changes weight precision, with one exception: the lm_head is quantized to int8 at load time, per row with one fp32 scale.

---

## Hardware and software requirements

Two platforms are supported. **Windows 11** runs the int4 checkpoint through the MoE offload ([below](#windows-11-moe-offload)), for machines whose GPU sees less memory. **Linux** keeps every weight in GPU-visible memory and runs both checkpoints with every feature. The tables list the environments everything in this README was measured on: these are tested versions, not minimum versions.

Common to both: an **Intel Panther Lake (Xe3) integrated GPU**. The kernels use bf16/fp16 DPAS and 2D block IO and are built for `-device ptl`; other GPUs are untested. Memory bandwidth directly sets decode speed.

### Windows 11 (tested environment)

| Item | Tested with |
|---|---|
| Machine | Core Ultra X7 358H laptop, Arc B390 iGPU, 32 GB LPDDR5x-9600 (about 16.5 GiB GPU-visible) |
| OS | Windows 11 Home 26H2 (build 26300) |
| GPU driver | Intel Arc graphics driver **32.0.101.8509** (ships the Level Zero loader `ze_loader.dll` and the OpenCL compiler the build uses; there is no ocloc on Windows) |
| Level Zero SDK | `level-zero-win-sdk-1.28.2.zip` from the [oneapi-src/level-zero releases](https://github.com/oneapi-src/level-zero/releases) (headers and `ze_loader.lib`) |
| C++ toolchain | Visual Studio Build Tools 2026 (**18.2**), workload "Desktop development with C++": MSVC **14.50.35717**, Windows SDK **10.0.26100.0** |
| bindgen | libclang **18.1.1** from `pip install libclang` (Python 3.13) |
| Rust | **1.100.1** (MSVC host, `x86_64-pc-windows-msvc`), pinned by `rust-toolchain.toml`; rustup 1.29.1 |
| Disk | NVMe with about 19 GB free next to the model for the expert file (18.6 GB) |
| Model | int4 only (the FP8 experts are twice as large) |

### Linux (tested environment)

| Item | Tested with |
|---|---|
| Machine | Core Ultra X7 368H, Arc B390 iGPU, 96 GB LPDDR5x-10667 |
| Memory needed | int4: about 33 GB for the GPU (weights 24.9 GB + 8-slot KV 8 GB), plus about 41 GB of page cache for the PLE table; FP8: weights 40.7 GB |
| CPU split | `--split` uses AVX2; fewer cores or less memory bandwidth means a smaller gain |
| OS / kernel | Ubuntu 26.04 LTS, Linux 7.0.2 with the in-tree `xe` driver |
| GPU runtime | Intel compute-runtime **26.14.37833.4**: `libze-intel-gpu1`, `libze-intel-gpu-dev`, `intel-opencl-icd`, `intel-ocloc`, `intel-ocloc-dev` |
| GPU compiler | IGC **2.32.7** (`libigc2`, `libigc-tools`, `libigc-dev`), gmmlib **22.10.0** (`libigdgmm12`, `libigdgmm-dev`) |
| Level Zero | loader and headers **1.28.2** (`libze1`, `libze-dev`) |
| bindgen | libclang **21.1.8** (`libclang1-21`) |
| C toolchain | gcc **15.2** (`build-essential`; the build takes the C headers from gcc) |
| Rust | **1.100.1**, pinned by `rust-toolchain.toml` (rustup 1.29.3 installs it automatically); crates locked in `Cargo.lock` |
| Permissions | the user is in the `render` group (access to `/dev/dri/renderD*`) |

Ubuntu 26.04's own archive has compute-runtime 26.05, which we have not tested; the versions above come from the [intel/compute-runtime releases](https://github.com/intel/compute-runtime/releases) (with the IGC and gmmlib versions each release lists) and the [oneapi-src/level-zero releases](https://github.com/oneapi-src/level-zero/releases).

---

## Build

The first build compiles every kernel variant and takes a while. Kernels are cached by content, with the compiler version in the cache key.

### Windows 11

1. Install the Intel Arc graphics driver, and Visual Studio Build Tools with the "Desktop development with C++" workload (MSVC and the Windows SDK).
2. Install Rust with `rustup-init.exe` (default host `x86_64-pc-windows-msvc`).
3. Unpack `level-zero-win-sdk-1.28.2.zip`, for example to `C:\level-zero-sdk` (it has `include\` and `lib\`).
4. Install libclang: `pip install libclang`; its `libclang.dll` is in `<python>\Lib\site-packages\clang\native`.
5. Build from a normal `cmd` window:

```bat
set Q4_ZE_SDK=C:\level-zero-sdk
set LIBCLANG_PATH=C:\path\to\python\Lib\site-packages\clang\native
cd qwen4_35b_a3b.rt
tools\build_windows.cmd
target\release\q4rt.exe probe info
```

`tools\build_windows.cmd` finds the newest Build Tools with vswhere, loads the x64 MSVC environment (`vcvars64.bat`) and runs `cargo build --release` (extra arguments go to cargo). The kernels are compiled from the same `.cl` sources as on Linux, by the driver's OpenCL compiler. The result is `target\release\q4rt.exe`; it needs `Q4_OFFLOAD=1` to run the model (next sections).

### Linux

```bash
# 1. GPU stack: compute-runtime 26.14, IGC 2.32.7, gmmlib 22.10.0 and Level Zero 1.28.2 (.deb packages from the
#    release pages above), then
sudo apt install build-essential libclang1-21 curl
sudo usermod -aG render $USER                      # log in again afterwards

# 2. Rust (rustup; the pinned 1.100.1 toolchain is installed on the first cargo call)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# 3. build
cd qwen4_35b_a3b.rt
~/.cargo/bin/cargo build --release                 # produces target/release/q4rt (kernels compiled with ocloc -device ptl)
./target/release/q4rt probe info                   # prints the GPU the engine sees
```

---

## Repository layout

```text
qwen4_35b_a3b.rt/
├── Cargo.toml, Cargo.lock      Rust workspace; crate versions locked
├── rust-toolchain.toml         pinned Rust toolchain (1.100.1)
├── crates/
│   ├── cli/                    the q4rt binary: decode, serve, probe; golden check
│   ├── server/                 OpenAI / Anthropic compatible HTTP server: scheduler, slots, /v1/metrics
│   ├── runtime/                the engine: weights, recorded decode step, prefill, MTP and draft policy,
│   │   │                       prefix cache, CPU+GPU split, vision tower, KV in CPU memory (kvcpu.rs)
│   │   └── offload/            MoE offload: expert file and heat file (store), T0 / T1 tiers (cache),
│   │                           unbuffered reads (io), next-layer expert prediction (predict), GPU budget (budget)
│   ├── kernels/                build.rs compiles kernels/ (ocloc on Linux, the driver's OpenCL on Windows)
│   ├── loader/                 safetensors checkpoint access, expected-tensor check
│   ├── model/                  model shape from config.json
│   ├── tokenizer/              Qwen4 tokenizer, chat template, response parser (reasoning, tool calls)
│   ├── vision/                 image preprocessing for the vision tower
│   ├── ze/                     safe Level Zero wrappers (every unsafe block of the engine is here)
│   └── ze-sys/                 raw Level Zero bindings (bindgen)
├── kernels/                    OpenCL C kernels, shared by Linux and Windows
│   ├── decode/  prefill/       decode step and chunked prefill
│   ├── moe/                    routed experts (int4 / FP8, DPAS; _t variants read experts through the offload table)
│   ├── mtp/  vision/           MTP head and vision tower
│   ├── include/                shared helpers
│   └── probe/                  hardware probes (q4rt probe)
├── assets/                     images for this README
├── golden/                     transformers reference outputs for the accuracy gate
├── tests/p5/                   server tests: OpenAI / Anthropic APIs, batching, agent loop, stress, vision
├── tools/
│   ├── build_windows.cmd       Windows build (MSVC environment + cargo)
│   └── oracle/                 transformers oracle: golden generation, tokenizer / chat / parser parity checks
├── studio/                     Q4RT Studio desktop client (Tauri 2 + React), see studio/README.md
└── LICENSE, NOTICE, THIRD_PARTY.md
```

---

## Windows 11 (MoE offload)

On a Windows 11 Panther Lake laptop the GPU can see only part of system memory (about 16.5 GiB on a 32 GB machine), which does not hold the 24.9 GB of int4 weights. With `Q4_OFFLOAD=1` the engine keeps the dense weights, the int8 lm_head and the KV cache on the GPU and splits the routed experts into three tiers:

- **T0:** the hottest experts of every layer, resident on the GPU, and every expert of the first two layers and, with MTP, of the MTP layer (no earlier layer can predict them). Its size is computed at startup from the GPU budget (Level Zero global memory and the DXGI budget, minus everything else and a margin); experts are ranked by a heat file.
- **T1:** a slot cache for the other experts, 2.5 GB by default, managed by ARC (recency and frequency lists), so the experts the tokens keep reusing survive one-off prefetches and prompt scans.
- **T2:** the expert file on disk (`q4rt_experts_int4.bin`, 18.6 GB including the MTP layer), read with unbuffered I/O so the page cache does not grow.

The MoE kernels read experts through a per-layer address table, so the output is **byte-identical** to the GPU-resident path; only the place the weights live changes. Decode hands each layer's routing over to a host thread, which fills the table and prefetches the next layer's predicted experts; prefill runs layer by layer over all chunks, so each cold expert is read once per prompt. MTP, prompt lookup and multi-slot batching work under offload. Only the int4 checkpoint is supported (FP8 experts are twice as large).

Requirements and build steps: [Windows 11 (tested environment)](#windows-11-tested-environment) and [Build / Windows 11](#windows-11).

### First run

```bat
set Q4_OFFLOAD=1
rem the first start writes q4rt_experts_int4.bin and its .meta (layout, fingerprint, checksums) next to the model
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128

rem optional: record which experts are used on your own prompts; later starts rank T0 by this heat file
set Q4_EXPERT_HEAT_OUT=..\Qwen4-35B-A3B-GPTQ-Int4\q4rt_expert_heat.bin
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300
set Q4_EXPERT_HEAT_OUT=
```

The expert file is written once. Every start compares its `.meta` with the model and rewrites the file if the model changed; record checksums are verified as experts are read.

### Server

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-GPTQ-Int4 --host 127.0.0.1 --port 8000
```

With `Q4_OFFLOAD=1` the server's defaults are the best measured settings: **128K context** (`--max-ctx 131072`, 8-bit KV), T1 2.5 GB, GPU margin 0.1 GB, prefill chunk 1024, MTP k=2 with prompt lookup, and greedy decoding for requests without a temperature (`--default-temperature 0`). At 32K+ contexts the KV cache (8-bit) lives in CPU memory by default, so its GPU budget goes to T0: at 128K the server keeps 113 of 256 experts per layer (plus layers 0-1 complete) instead of about 90 with the 2.0 GB KV cache on the GPU (`Q4_KV_CPU=0`). `--slots 4` works as on Linux.

### Performance (Arc B390 laptop, 32 GB LPDDR5x, int4 group 32)

**Best measured performance, 1K and 4K prompts.** `q4rt decode` on a document-summary prompt, 256 generated tokens, greedy, best run:

| Prompt | Mode | TTFT | TPOT | T0 (resident experts per layer) |
|---|---|---:|---:|---|
| 1K (1020 tokens) | plain | 2.39 s | **58.4 ms** (17.1 tok/s) | 130 / 256 = 51%, layers 0-1 all 256 |
| 1K | MTP k=2 + prompt lookup | 2.56 s | **38.2 ms** (26.2 tok/s) | 125 / 256 = 49%, layers 0-1 all 256 |
| 4K (4094 tokens) | plain | 5.28 s | **60.8 ms** (16.4 tok/s) | 130 / 256 = 51%, layers 0-1 all 256 |
| 4K | MTP k=2 + prompt lookup | 5.56 s | **43.5 ms** (23.0 tok/s) | 125 / 256 = 49%, layers 0-1 all 256 |
| 1K, 128K context (the server's) | MTP k=2 + prompt lookup | 2.70 s | **41.8 ms** (23.9 tok/s) | 117 / 256 = 46%, layers 0-1 all 256; KV in CPU memory |
| 4K, 128K context | MTP k=2 + prompt lookup | 5.98 s | **45.4 ms** (22.0 tok/s) | 117 / 256 = 46%, layers 0-1 all 256; KV in CPU memory |

For the shortest TTFT on long prompts use `Q4_EXPERT_CACHE_GB=1.5 Q4_GPU_MARGIN_GB=0.2` and `--prefill 2048`: 4K in **4.71 s** (TPOT then 64.5 ms). Best of 3 alternating runs per row, the same output in every run; the 8K rows are `q4rt decode`'s default context, the 128K rows the server's.

**Skipping the experts not in memory (`Q4_EXPERT_SKIP_MISSING=1`, experiment, off by default, changes the output).** Same runs with the switch on; best of 2 runs, TTFT unchanged (prefill stays exact):

| Prompt | Context | Plain | MTP k=2 + prompt lookup |
|---|---|---:|---:|
| 1K | 8K | **53.3 ms** (18.8 tok/s) | **30.6 ms** (32.7 tok/s) |
| 4K | 8K | **56.4 ms** (17.7 tok/s) | **34.2 ms** (29.2 tok/s) |
| 1K | 128K | **53.7 ms** (18.6 tok/s) | **31.8 ms** (31.4 tok/s) |
| 4K | 128K | **57.5 ms** (17.4 tok/s) | **35.4 ms** (28.2 tok/s) |
| Short prompt (haiku) | 8K | 50.3 ms (19.9 tok/s) | 32.0 ms (31.2 tok/s) |

No decode step waits for the SSD: plain decode is 7–10% and MTP 20–22% faster than the exact path; MTP acceptance stays at 0.72–0.82. The text departs from the exact output after a few dozen tokens; the answers of the samples tried (summary, math, code) stay correct, but the quality has not been benchmarked. Through the server (128K, vision tower loaded, so T0 is smaller), short chats run at about 34–37 ms/token after warm-up.

**Configuration of these runs:**

| Item | Setting |
|---|---|
| Variables | `Q4_OFFLOAD=1` (T1 2.5 GB and GPU margin 0.1 GB are its defaults), `--prefill 1024`, `q4rt decode`'s 8192-position context; plain rows add `Q4_MTP=0 Q4_LOOKUP=0`, MTP rows `--mtp 2` |
| T0 | sized at startup from the GPU budget (Level Zero reports 17.68 GB, 17.30 GB in use after loading), ranked by a heat file recorded with `Q4_EXPERT_HEAT_OUT` on 12 mixed prompts (code, English and Chinese prose, Q&A) |
| T1 | 1412 slots, 2.50 GB, ARC replacement (prompt chunks treated as scans) |
| Prefetch | per row (decode, and every row of an MTP verify or a batch) the top 12 predicted experts of the next layer and the top 4 of the one after it; the MTP layer from a per-token memo; reads a layer waits for go before queued prefetches; 4 I/O threads |
| Prefill | layer-grouped (each cold expert read once per prompt), PLE rows read in the background |
| KV cache | 8-bit (KV8, the default with the offload); on the GPU at 8K (0.12 GB), in CPU memory at 32K+ (the default; 1.57 GB of host memory at 128K) |
| MTP | k=2 with prompt-lookup drafts and the calibrated step policy; acceptance 0.80 (1K) / 0.73 (4K) |
| Off | vision tower, CPU split (no gain: CPU and GPU share the memory bus) |
| Waiting for reads (decode phase, 1K plain) | 4.3 expert reads per token at the handoff, 5.9 ms per token; none in layers 0-1 |

The default GPU margin of 0.1 GB leaves little headroom below the GPU limit; set `Q4_GPU_MARGIN_GB=0.2` or more if other programs use the GPU.

```bat
set Q4_OFFLOAD=1
rem plain
set Q4_MTP=0& set Q4_LOOKUP=0
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024
rem MTP
set Q4_MTP=& set Q4_LOOKUP=
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024 --mtp 2
```

**Short prompt and long contexts:**

| Case | Value |
|---|---:|
| Short prompt (haiku), plain decode | 52.7 ms/token (19.0 tok/s) |
| Short prompt (haiku), MTP k=2 + prompt lookup | 40.3 ms/token |
| 128K context (KV on the GPU) | 63 ms/token |
| 256K context, `Q4_KV_CPU=1` | 58.2 ms/token |
| 1M context, `Q4_KV_CPU=1` | 88.2 ms/token (11.4 GB of host memory for the KV) |

With the KV cache on the GPU, 256K still fits (about 80 ms/token, since T0 shrinks); 512K does not. `Q4_KV_CPU=1` keeps the whole KV cache (8-bit) in ordinary CPU memory and copies only the rows each layer needs into a GPU staging buffer, so T0 keeps its size; the output is byte-identical.

### Options

| Variable | Default | Description |
|---|---|---|
| `Q4_OFFLOAD=1` | off | Turn on MoE offload (int4) |
| `Q4_EXPERT_GPU_RATIO` | auto | Fraction of experts in T0 (0–1); by default the largest that fits the budget |
| `Q4_GPU_MARGIN_GB` | 0.1 | GPU memory left free when sizing T0 (raise it when other programs use the GPU) |
| `Q4_EXPERT_CACHE_GB` | 2.5 | T1 slot cache size (1.5 gives a faster TTFT, ~2 ms/token slower decode) |
| `Q4_EXPERT_PREFETCH` | 12 | Experts predicted and prefetched per row for the next layer |
| `Q4_EXPERT_PREFETCH2` | 4 | Experts predicted and prefetched per row for the layer after it |
| `Q4_EXPERT_PREFETCH_ROWS` | 2 | MTP verify / batch lists: rows' worth of merged candidates read per layer |
| `Q4_EXPERT_CACHE_POLICY` | arc | T1 replacement: `arc` or `lru` |
| `Q4_EXPERT_T0_FULL` | 2 | First layers whose experts are all in T0 (fewer when the budget is small) |
| `Q4_EXPERT_T0_FULL_MTP=0` | on | With MTP, do not keep every expert of the MTP layer in T0 |
| `Q4_EXPERT_SKIP_MISSING=1` | off | **Experiment, changes the output**: during decode / verify / batch, an expert that is not in T0 and has no completed T1 slot is skipped instead of read (it contributes 0 and the token's other routing weights are scaled by 1 / (1 − its weight)). No read waits; prompt prefill stays exact. Measured: 7–10% faster plain decode, 20–22% faster MTP (see Performance); answers stay correct in the samples tried, but the text differs from the exact output |
| `Q4_EXPERT_TOKEN_MEMO=0` | on | Turn off the per-token memo that prefetches the first layers' and the MTP layer's experts |
| `Q4_EXPERT_IO_THREADS` | 4 | Expert read threads |
| `Q4_EXPERT_FILE` | next to the model | Path of the expert file |
| `Q4_EXPERT_HEAT` / `Q4_EXPERT_HEAT_OUT` | `q4rt_expert_heat.bin` next to the expert file | Heat file used to rank T0 / written after a `decode` run |
| `Q4_EXPERT_VERIFY=0` | on | Do not check each expert read against its checksum |
| `Q4_PF_GROUP` | auto | Layers per prefill group (by default from the T1 size) |
| `Q4_PF_GROUP_TOKENS` | 16384 | Tokens per prefill super-chunk (longer prompts are split) |
| `Q4_KV_CPU` | auto | `1`: KV cache in CPU memory, `0`: on the GPU; by default in CPU memory at 32K+ contexts (when it fits the free physical memory) |
| `Q4_KV_CPU_STAGE` | 65536 | Rows of the per-layer GPU staging buffer |
| `Q4_KV_CPU_CHECK=1` | off | Compare the staged KV against the host copy (debugging) |
| `Q4_MTP=0` | on | Do not load the MTP layer (frees its experts' budget) |
| `Q4_VISION=1` | off with offload | Load the vision tower |

### Monitor

Studio's monitor panel has a **MoE offload** section (from `/v1/metrics` and `/v1/metrics/experts`): where expert uses were served from (T0, T1, prefetched, read from disk) overall and per layer, the time spent waiting for reads, and a layer × expert heat map of use counts and current tiers.

---

## Linux: best measured performance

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

## Linux: quick start

The commands below are for Linux. On Windows set `Q4_OFFLOAD=1` first and run `target\release\q4rt.exe` (see [Windows 11 (MoE offload)](#windows-11-moe-offload)); the HTTP API, the command-line options and Studio are the same on both.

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
| `--max-ctx` | 65536 (131072 with `Q4_OFFLOAD=1`) | Maximum context (with several slots, the KV pool is split evenly across them) |
| `--prefill` | 2048 | Prefill chunk size in tokens |
| `--mtp` | 2 | MTP drafts per verify step for greedy requests; 0 = off |
| `--split` | off | CPU+GPU split; recommended |
| `--slots` | 1 | Concurrent sequences, up to 8 |
| `--kv-pool-gb` | 0 (auto) | KV pool for the slots: 8 GB for int4, 12 GB for FP8 by default |
| `--default-temperature` | 1.0 (0 with `Q4_OFFLOAD=1`) | Temperature for requests that set none; 0 lets them use MTP |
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
| `Q4_KV8=1` | 8-bit KV (Q8_0): half the KV memory, allows 1M contexts. On by default with `Q4_OFFLOAD=1` (`Q4_KV8=0` forces BF16 KV) |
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
