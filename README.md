# qwen4_35b_a3b.rt

English | [中文](README_zh.md)

**qwen4_35b_a3b.rt** is an inference engine written specifically for **Qwen4-35B-A3B** on the Intel Panther Lake (Xe3) integrated GPU.

- **Implementation:** Rust + Level Zero + OpenCL C kernels: one set of sources, compiled offline with ocloc on Linux and by the driver's OpenCL compiler on Windows.
- **Two platforms:** on Windows 11 laptops the int4 model runs with **MoE offload**: the hottest routed experts stay on the GPU and the rest stream from an NVMe expert file ([Windows 11 (MoE offload)](#windows-11-moe-offload)). On Linux every weight stays in GPU-visible shared memory.
- **Whole-step replay:** the entire decode step is recorded once into a command list and replayed every step, similar to CUDA Graph.
- **CPU assist:** the CPU computes part of the weight rows to add bandwidth on top of the GPU's read path.
- **Serving:** an OpenAI / Anthropic compatible HTTP server with tool calls, reasoning content, image input, MTP speculative decoding, prefix cache and 8-way continuous batching.

![Q4RT Studio with qwen4_35b_a3b.rt on Windows 11](assets/qwen4_35b_a3b_rust.gif)

*Model: [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) (GPTQ int4, safetensors). Q4RT Studio on a Windows 11 laptop (Arc B390), MoE offload.*

![Q4RT Studio with the OpenVINO IR int4 checkpoint on Windows 11](assets/qwen4_35b_a3b_ov.gif)

*Model: [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) (OpenVINO IR, int4). Same laptop and settings.*

Three checkpoints are supported:

| Model | Quantization | Notes |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | Routed experts and the PLE table in MXFP8 (E4M3 + E8M0, auto-round RTN), everything else BF16 | Main baseline; outputs pass the golden gate (judged against transformers 5.26 in fp32) |
| [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) | OpenVINO IR (NNCF, data-free): every language-model and MTP matrix in int4 asymmetric group 128 (4-bit weights, fp16 scale, 4-bit zero point); lm_head int8 asymmetric; embedding, PLE table and vision tower int8 symmetric | Read directly from the IR, no conversion; MoE offload only (`Q4_OFFLOAD=1`, tested on Windows 11); the fastest checkpoint ([OpenVINO int4](#openvino-int4)) |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | Routed experts in GPTQ int4 (group 128; newer revisions use group 32, which the MoE offload path supports); MTP experts and the PLE table BF16; everything else BF16 | Faster; outputs agree with FP8 in meaning, not guaranteed word for word |

All are quantized from the original [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Put the downloaded model next to the repository, e.g. `../Qwen4-35B-A3B-GPTQ-Int4`.

The engine never changes weight precision, with one exception: the lm_head of the safetensors checkpoints is quantized to int8 at load time, per row with one fp32 scale.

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
│   ├── ovir/                   OpenVINO IR reader: graph parsing, tensor mapping to the engine's names, int4 / int8 constants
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

On a Windows 11 Panther Lake laptop the GPU sees only part of system memory (about 16.5 GiB on a 32 GB machine), less than the 24.9 GB of int4 weights. With `Q4_OFFLOAD=1` the dense weights and the most used experts stay on the GPU, and the other experts are read on demand from an expert file on the NVMe disk. By default an expert that is not in memory yet is skipped during decode instead of waited for; this is faster but changes the output (`Q4_EXPERT_SKIP_MISSING=0` gives output identical to the GPU-resident path). The int4 checkpoints are supported (GPTQ and [OpenVINO int4](#openvino-int4)).

Requirements and build steps: [Windows 11 (tested environment)](#windows-11-tested-environment) and [Build / Windows 11](#windows-11).

### First run

```bat
set Q4_OFFLOAD=1
rem the first start writes the expert file (q4rt_experts_int4.bin, 18.6 GB) next to the model
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128
```

### Server

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-GPTQ-Int4 --host 127.0.0.1 --port 8000
```

With `Q4_OFFLOAD=1` the server defaults to a 128K context, MTP k=2 with prompt lookup, and greedy decoding for requests without a temperature.

### Performance (Arc B390 laptop, 32 GB LPDDR5x, GPTQ int4 group 32)

`q4rt decode` with the defaults, document-summary prompt, 256 generated tokens, greedy:

| Prompt | Context | Mode | TTFT | TPOT |
|---|---|---|---:|---:|
| 1K | 8K | plain | 2.63 s | **48.1 ms** (20.8 tok/s) |
| 1K | 8K | MTP k=2 | 2.82 s | **27.1 ms** (36.9 tok/s) |
| 1K | 128K | plain | 2.79 s | **48.4 ms** (20.7 tok/s) |
| 1K | 128K | MTP k=2 | 3.40 s | **26.9 ms** (37.2 tok/s) |
| 4K | 8K | plain | 5.99 s | **49.8 ms** (20.1 tok/s) |
| 4K | 8K | MTP k=2 | 6.30 s | **30.0 ms** (33.3 tok/s) |
| 4K | 128K | plain | 6.35 s | **51.3 ms** (19.5 tok/s) |
| 4K | 128K | MTP k=2 | 6.70 s | **30.2 ms** (33.1 tok/s) |

```bat
set Q4_OFFLOAD=1
rem plain: set Q4_MTP=0& set Q4_LOOKUP=0 and drop --mtp 2
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024 --mtp 2
```

### OpenVINO int4

The engine reads the OpenVINO IR export [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) directly (`openvino_language_model.xml` / `.bin`, `openvino_mtp_model.*`, the embedding and tokenizer files): no OpenVINO runtime and no conversion step. Pass the model directory as for the other checkpoints; the format is detected from `openvino_language_model.xml`.

- The int4 dense layers are read as they are (4-bit weights, fp16 scale, 4-bit zero point; dequantized exactly in the kernels), so a token reads about 2.3 GB instead of 4.9 GB for the GPTQ checkpoint (BF16 dense layers).
- The lm_head is used as the IR stores it (int8). The GDN short-convolution weights are converted to BF16 at load, as the safetensors checkpoints store them.
- `Q4_OFFLOAD=1` is required. The first start writes the expert file `q4rt_experts_ov_int4.bin` (17.2 GB) next to the model.
- Tested on Windows 11. Image input (vision tower) has not been tested with this checkpoint yet.

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-int4-ov --prompt "Write a haiku about the moon." --n 128
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-int4-ov --host 127.0.0.1 --port 8000
rem check an IR export: tensor mapping and shapes (--load also loads it)
target\release\q4rt.exe ov-inspect ..\Qwen4-35B-A3B-int4-ov
```

Performance with the same settings as the GPTQ table above:

| Prompt | Context | Mode | TTFT | TPOT |
|---|---|---|---:|---:|
| 1K | 8K | plain | 2.18 s | **23.6 ms** (42.4 tok/s) |
| 1K | 8K | MTP k=2 | 1.86 s | **19.0 ms** (52.6 tok/s) |
| 1K | 128K | plain | 1.84 s | **23.8 ms** (42.0 tok/s) |
| 1K | 128K | MTP k=2 | 1.99 s | **19.0 ms** (52.6 tok/s) |
| 4K | 8K | plain | 4.74 s | **24.7 ms** (40.5 tok/s) |
| 4K | 8K | MTP k=2 | 5.04 s | **20.4 ms** (49.0 tok/s) |
| 4K | 128K | plain | 5.05 s | **26.1 ms** (38.3 tok/s) |
| 4K | 128K | MTP k=2 | 5.45 s | **20.9 ms** (47.8 tok/s) |

### Accuracy and skipping SSD experts

GSM8K (test, first 200) and MMLU (300 questions sampled over the test split) through the server with its defaults (128K context, MTP k=2, greedy, thinking off):

| Checkpoint | Experts not in memory | GSM8K | MMLU |
|---|---|---:|---:|
| GPTQ int4 | read (`Q4_EXPERT_SKIP_MISSING=0`) | 192 / 200 | 213 / 300 |
| GPTQ int4 | skipped (default) | 122 / 200 | 211 / 300 |
| OpenVINO int4 | read (`Q4_EXPERT_SKIP_MISSING=0`) | 177 / 200 | 208 / 300 |
| OpenVINO int4 | skipped (default) | 181 / 200 | 208 / 300 |

- Skipping costs accuracy only when many experts are missing. The OpenVINO checkpoint keeps 164 of 256 experts per layer on the GPU in the server's 128K configuration and skips only a few of the 320 expert uses per token (1.75 measured with 184 per layer): no measurable loss. The GPTQ checkpoint has BF16 dense layers and keeps only 109 of 256 experts per layer; it skips about 27 uses per token (27.5 measured with 107 per layer), and long answers such as GSM8K's start to go wrong.
- With the GPTQ checkpoint, set `Q4_EXPERT_SKIP_MISSING=0` for math, code and other long, exact answers.
- The OpenVINO checkpoint scores below GPTQ with every expert read (GSM8K 177 vs 192); its export uses data-free int4 for every matrix.

### Options

| Variable | Default | Description |
|---|---|---|
| `Q4_OFFLOAD=1` | off | Turn on MoE offload (int4) |
| `Q4_EXPERT_GPU_RATIO` | auto | Fraction of each layer's experts kept on the GPU (0–1); by default as many as the GPU memory allows |
| `Q4_EXPERT_CACHE_GB` | 2.5 | Cache for experts read from disk |
| `Q4_GPU_MARGIN_GB` | 0.1 | GPU memory left free (raise it when other programs use the GPU) |
| `Q4_EXPERT_SKIP_MISSING=0` | on | Wait for every expert instead of skipping the ones not in memory: exact output, slower decode |
| `Q4_KV_CPU` | auto | `1` / `0`: KV cache in CPU / GPU memory; by default in CPU memory at 32K+ contexts |
| `Q4_EXPERT_FILE` | next to the model | Path of the expert file |
| `Q4_EXPERT_HEAT_OUT` | | Record which experts your prompts use; later starts keep those on the GPU |
| `Q4_VISION=1` | off with offload | Load the vision tower (image input) |

### Monitor

Studio's monitor panel shows where expert uses come from (GPU, cache, disk) overall and per layer.

---

## Linux: best measured performance

Single request with `--split` (CPU+GPU split):

| Case | int4 | FP8 |
|---|---:|---:|
| Plain decode (short context) | **40.3 ms (24.8 tok/s)** | 45.0 ms (22.2 tok/s) |
| MTP k=2 (code) | **24.2 ms (41 tok/s)** | 27.5 ms |
| MTP k=2 (prose) | 31.1–32.3 ms | 34.2–34.8 ms |
| TTFT, 1.2K / 4.9K prompt | 0.85 s / 3.40 s | 0.90 s / 3.37 s |

With `--slots 8` (int4) the server reaches 82.8 tok/s aggregate over 8 concurrent requests. Weights in GPU memory: int4 24.9 GB, FP8 40.7 GB.

---

## Linux: quick start

The commands below are for Linux. On Windows set `Q4_OFFLOAD=1` first and run `target\release\q4rt.exe` (see [Windows 11 (MoE offload)](#windows-11-moe-offload)); the HTTP API, the command-line options and Studio are the same on both.

### Start the server

```bash
./target/release/q4rt serve ../Qwen4-35B-A3B-GPTQ-Int4 \
    --port 8011 --split --slots 8 --mtp 2 --default-temperature 0
```

Loading takes about 30 s; the log then prints `ready: ...`. For the FP8 model change the path to `../Qwen4-35B-A3B-MXFP8-AutoRound`.

`serve` options:

| Option | Default | Description |
|---|---|---|
| `--port` / `--host` | 8000 / 0.0.0.0 | Listen address |
| `--max-ctx` | 65536 (131072 with `Q4_OFFLOAD=1`) | Maximum context |
| `--prefill` | 2048 | Prefill chunk size in tokens |
| `--mtp` | 2 | MTP drafts for greedy requests; 0 = off |
| `--split` | off | CPU+GPU split; recommended on Linux |
| `--slots` | 1 | Concurrent sequences, up to 8 |
| `--default-temperature` | 1.0 (0 with `Q4_OFFLOAD=1`) | Temperature for requests that set none; 0 (greedy) lets them use MTP |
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
| `POST /v1/chat/completions` | OpenAI chat: streaming, tool calls, reasoning content, images, logprobs |
| `POST /v1/completions` | Text completion |
| `POST /v1/messages` | Anthropic Messages API |
| `GET /v1/models`, `GET /health` | Model list; health check (503 while loading) |
| `GET /v1/metrics` | Server state for the monitor |
| `POST /tokenize`, `POST /detokenize` | Tokenize and detokenize |

Reasoning effort: set `reasoning_effort` (none / low / medium / high / xhigh), or `chat_template_kwargs.enable_thinking=false`.

### Command line

```bash
# one greedy generation, prints ms/token
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128 --split

# long prompt with MTP
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300 --mtp 2 --split
```

### Desktop client: Q4RT Studio

`studio/` holds the companion desktop app (Tauri 2 + React) with chat, an agent mode, a monitor panel and a skills page. Set the server address in its settings (an OpenAI-compatible URL such as `http://<server>:8011/v1`). On Windows the one-click installer `Q4RT-Studio-OneClick-windows-x64.exe` installs it without admin rights; see `studio/README.md` for building and installing.

---

## Accuracy regression (golden)

`golden/` holds transformers 5.26 reference outputs for 21 prompts. Check the FP8 checkpoint against them:

```bash
./target/release/q4rt decode ../Qwen4-35B-A3B-MXFP8-AutoRound --golden golden/*.bf16.json > golden.jsonl
```

Each line reports the flipped tokens (`wrong`) and the top-5 logit deviation from fp32; a build passes when both are at most 1.1 × those of transformers bf16. The scripts that regenerate the golden set are in `tools/oracle/`.

---

## Environment variables

| Variable | Description |
|---|---|
| `Q4_KV8=1` | 8-bit KV cache: half the KV memory, allows 1M contexts (on by default with `Q4_OFFLOAD=1`) |
| `Q4_LOOKUP=0` | Turn off prompt-lookup drafts |
| `Q4_MAX_QUEUE` | Queue limit, 16 by default; beyond it requests get 429 |
