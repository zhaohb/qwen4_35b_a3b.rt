# qwen4_35b_a3b.rt

[English](README.md) | 中文

**qwen4_35b_a3b.rt** 是为 **Qwen4-35B-A3B** 在 Intel Panther Lake（Xe3）核显上专门写的推理引擎。

- **实现方式：** Rust + Level Zero + OpenCL C kernel（用 ocloc 离线编译）。
- **权重常驻核显共享内存：** 不做 MoE offload。
- **整步录制回放：** 整个 decode 步录成一条 command list，每步直接重放，类似 CUDA Graph。
- **CPU 分担：** CPU 计算一部分权重行，用来补 GPU 读带宽的不足。
- **服务：** 对外提供 OpenAI / Anthropic 兼容的 HTTP 服务，支持工具调用、思考内容、图像输入、MTP 投机解码、prefix cache，以及 8 路连续批处理。

支持两种 checkpoint：

| 模型 | 量化 | 说明 |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | 路由专家与 PLE 表为 MXFP8（E4M3 + E8M0，auto-round RTN），其余 BF16 | 主基线，输出过 golden gate（对 transformers 5.26 fp32 判定） |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | 路由专家为 GPTQ int4（group 128），MTP 专家与 PLE 表 BF16，其余 BF16 | 更快；输出与 FP8 语义一致，不保证逐字相同 |

两者都由原始模型 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 量化而来。下载后放在仓库的上一级目录，例如 `../Qwen4-35B-A3B-GPTQ-Int4`。

除了 int8 lm_head，不改任何权重精度。int8 lm_head 在加载时按行量化，每行一个 fp32 scale。

---

## 硬件与软件要求

| 项目 | 要求 |
|---|---|
| GPU | **Intel Panther Lake（Xe3）核显**：kernel 用 `ocloc -device ptl` 编译，用到 bf16/fp16 DPAS 和 2D block IO；其他 GPU 未测试 |
| CPU | CPU split（`--split`）用 AVX2；CPU 核数和内存带宽越少，split 的收益越小 |
| 内存 | int4 需要约 33 GB 给 GPU（权重 24.9 GB + 8 路 KV 8 GB），PLE 表另需约 41 GB 页缓存才能达到下面的速度；内存带宽直接决定 decode 速度 |
| 操作系统 | Linux，xe 驱动需要支持 PTL 核显 |
| GPU 软件栈 | Level Zero 头文件和 loader，以及支持 `-device ptl` 的 ocloc |
| 工具链 | Rust，由 `rust-toolchain.toml` 固定，rustup 会自动安装；依赖版本由 `Cargo.lock` 固定 |

---

## 最佳性能（实测）

单路请求，`--split`（CPU+GPU split）。

### Decode（每 token 耗时）

| 场景 | int4 | FP8 |
|---|---:|---:|
| 普通 decode（短上下文） | **40.3 ms（24.8 tok/s）** | 45.0 ms（22.2 tok/s） |
| 普通 decode（1K 上下文） | 41.0 ms | 45.6 ms |
| MTP k=2：代码（Rust，300 token） | **24.2 ms（41 tok/s）**；最好一次 23.1 ms | 27.5 ms |
| MTP k=2：英文散文 | 31.1 ms | 34.2 ms |
| MTP k=2：中文 | 32.3 ms | 34.8 ms |

- **MTP 不改变输出：** 输出和普通 greedy decode 逐 token 相同。

### Prefill（TTFT）

| prompt 长度 | int4 | FP8 |
|---|---:|---:|
| 1.2K token | 0.85 s | 0.90 s |
| 4.9K token | 3.40 s | **3.37 s** |
| 14.6K token | 10.06 s | **9.88 s** |

### 并发（`--slots 8`，int4，只用 GPU）

| 同时请求数 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 每步耗时 | 47.0 ms | 54.1 ms | 67.8 ms | 95.6 ms |
| 合计吞吐 | 21.3 tok/s | 36.9 tok/s | 59.0 tok/s | **82.8 tok/s（单路的 3.9 倍）** |

- **单路时走 MTP：** 只剩一个请求时自动切回 MTP，约 35～41 tok/s。
- **FP8 的 8 路合计：** 64.0 tok/s。

### 内存与其他

| 项目 | 数值 |
|---|---|
| 常驻核显的权重 | int4 **24.9 GB**，FP8 40.7 GB（PLE n-gram 表留在文件页缓存里，由 CPU 取行） |
| 上下文 | 默认 64K；8-bit KV（`Q4_KV8=1`）下可开 1M，1M 上下文短 prompt decode 仍是 45.2 ms（FP8） |
| 视觉塔 | 640×480 图像 0.20 s，image embedding 与 transformers 的 cosine 为 0.9993 |

---

## 构建

需要 Level Zero 头文件和 loader、ocloc（构建时用 `ocloc -device ptl` 编译 kernel），以及 libclang（bindgen 用）。

测试所用版本（不是最低要求）：Level Zero loader 1.28.2，compute-runtime / ocloc 26.14，IGC 2.32.7，libclang 21，
Rust 1.100.1（由 `rust-toolchain.toml` 固定）。

```bash
cd qwen4_35b_a3b.rt
~/.cargo/bin/cargo build --release        # 生成 target/release/q4rt
```

kernel 按内容寻址缓存，缓存 key 里带 ocloc / IGC 版本号。第一次构建会编译所有 kernel 变体，耗时较长。

---

## 快速开始

### 启动服务（推荐配置）

```bash
# 重启前先清理旧进程和页缓存
pkill -x q4rt; sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'

./target/release/q4rt serve ../Qwen4-35B-A3B-GPTQ-Int4 \
    --port 8011 --split --slots 8 --mtp 2 --default-temperature 0
```

- 加载约 26 s（int4），之后日志打印 `ready: ...`；PLE 表会在后台读进页缓存，约 20～30 s。
- `--default-temperature 0`：请求里没写 temperature 时按 greedy 处理，才能用上 MTP。很多 agent 客户端不传 temperature，模型默认的 temperature 1.0 会让它们用不上 MTP。
- 换成 FP8 模型：把路径改成 `../Qwen4-35B-A3B-MXFP8-AutoRound`。

`serve` 的参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--port` / `--host` | 8000 / 0.0.0.0 | 监听地址 |
| `--max-ctx` | 65536 | 最大上下文（多 slot 时按 KV 池大小均分给每路） |
| `--prefill` | 2048 | prefill 的 chunk 大小（token） |
| `--mtp` | 2 | greedy 请求每次 verify 的 MTP 草稿数，0 = 关 |
| `--split` | 关 | CPU+GPU split，建议打开 |
| `--slots` | 1 | 并发路数，最多 8 |
| `--kv-pool-gb` | 0（自动） | 多 slot 的 KV 池大小：int4 默认 8 GB，FP8 默认 12 GB |
| `--default-temperature` | 1.0 | 请求未指定 temperature 时用的值，设成 0 可以用上 MTP |
| `--served-name` | qwen4-35b-a3b | `/v1/models` 返回的模型名 |

### 调用

```bash
curl http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "用 python 写一个堆排序"}],
  "temperature": 0, "stream": true
}'
```

| 接口 | 说明 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 对话，支持 SSE 流式、工具调用、`tool_choice`、思考内容（`reasoning_content`）、图像（`image_url` data URL）、logprobs、各种采样参数 |
| `POST /v1/completions` | 文本补全，prompt 可以是字符串或 token id 数组 |
| `POST /v1/messages` | Anthropic Messages API，支持 thinking / tool_use / 图像 |
| `GET /v1/models`, `GET /health` | 模型列表；健康检查（加载中返回 503） |
| `GET /v1/metrics` | 调度状态：slot、队列、prefill 进度、最近 64 步耗时、tok/s |
| `POST /tokenize`, `POST /detokenize` | 分词和反分词（支持传 `messages`） |

- **思考强度：** 用 `reasoning_effort`（none / low / medium / high / xhigh）或 `chat_template_kwargs.enable_thinking=false` 控制。
- **MTP 的使用条件：** 只有 greedy（temperature 0）并且同一时间只有一路请求时才会用 MTP；多路并发时都走普通 decode。

### 命令行

```bash
# 单次生成（greedy），打印 ms/token
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128 --split

# 长 prompt + chunked prefill + MTP
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300 --prefill 2048 --mtp 2 --split

# 硬件探针（launch 间隔、带宽、fence 等）
./target/release/q4rt probe all
```

### 桌面客户端 Q4RT Studio

`studio/` 目录是配套的桌面应用，用 Tauri 2 + React 写成，内置 DeepSeek Harness（dsh）agent。功能包括对话、agent 模式、监控面板（读 `/v1/metrics`）和技能页，服务地址在设置里配置（OpenAI 兼容地址，例如 `http://<服务器>:8011/v1`）。

- **Windows：** 一键安装包 `Q4RT-Studio-OneClick-windows-x64.exe`，双击后静默安装并自动打开，不需要管理员权限。
- **Linux：** AppImage / deb，加上 `install-linux.sh`。Linux 版已经打包，但还没有做运行测试。
- 安装包由 Studio 的构建脚本生成（`app/desktop` 下 `npm run build`，Linux 在 docker 里构建）。

构建和安装说明见 `studio/README.md`。

---

## 精度回归（golden）

`golden/` 里是 transformers 5.26 对 21 个 prompt 的参考输出。prompt 覆盖代码、中文 / 日文 / 韩文、数学、SQL、长 system prompt、多轮对话和工具调用：

- `*.bf16.json`：transformers 用 bf16 跑出来的结果，包括 prompt 的 token id、生成的 token id，以及每一步的 top-5 logit；
- `*.fp32.json`：同一串 token 用 fp32 判定的结果，作为真值。

在 FP8 checkpoint 上运行检查（oracle 就是用它生成的）。引擎沿着参考 token 逐步走（teacher forcing），每个 prompt 输出一行 JSON：

```bash
./target/release/q4rt decode ../Qwen4-35B-A3B-MXFP8-AutoRound --golden golden/*.bf16.json > golden.jsonl
# 加 --prefill 2048 检查分块 prefill 路径，加 --split 检查 CPU+GPU split

python3 - <<'EOF'
import json
r = [json.loads(l) for l in open("golden.jsonl")]
print("steps", sum(x["steps"] for x in r), "wrong", sum(x["wrong"] for x in r), "undetermined", sum(x["undetermined"] for x in r))
for k in ("engine_vs_fp32", "transformers_bf16_vs_fp32"):
    v = [x["top5_logit_abs_dev"][k]["mean"] for x in r]
    print(k, "mean", round(sum(v) / len(v), 4))
EOF
```

**通过标准：**
- **翻转数：** 全部 928 步的 `wrong` 合计 ≤ 34，也就是 transformers bf16 自身相对 fp32 的翻转数 × 1.1。如果某一步接近平票，引擎选的是参考答案的第二名，这一步记为 `undetermined`，不算错。
- **logit 偏差：** 引擎 top-5 相对 fp32 的偏差（`engine_vs_fp32`），不超过 transformers bf16 自身偏差（`transformers_bf16_vs_fp32`）的 1.1 倍。

改了 kernel 或数值路径后都要跑一遍。只为提速、不动数值的改动，通常对比输出 hash 和上一版是否一致就够了。

**重新生成 golden**（只在要改 prompt 时才需要；要在 CPU 上跑 35B 模型，每个 prompt 几分钟到几十分钟）：

```bash
tools/oracle/setup_venv.sh                       # 建 venv：transformers 5.26.0 + torch-cpu（需要代理时先设置 https_proxy）
VENV=../oracle-venv/bin/python
$VENV tools/oracle/qwen4_oracle.py selfcheck ../Qwen4-35B-A3B-MXFP8-AutoRound          # 自检：流式 oracle == 原生 transformers
$VENV tools/oracle/qwen4_oracle.py golden ../Qwen4-35B-A3B-MXFP8-AutoRound golden --dtype bf16 --set small   # 再跑一次 --set big
$VENV tools/oracle/qwen4_oracle.py judge  ../Qwen4-35B-A3B-MXFP8-AutoRound golden      # fp32 判定 -> *.fp32.json
```

`tools/oracle/` 里还有分词器、对话编码器、回复解析器和模型自带 Python 实现的一致性检查脚本（`tok_parity.py`、`chat_parity.py`、`parse_parity.py`）。

---

## 常用环境变量

| 变量 | 说明 |
|---|---|
| `Q4_KV8=1` | 8-bit KV（Q8_0），KV 减半，可以开到 1M 上下文 |
| `Q4_PLE_MMAP=0` | 把 PLE 表放进 GPU 内存（默认留在文件里，由 CPU 取行） |
| `Q4_PLE_PREFETCH=0` | 关闭启动后在后台把 PLE 表读进页缓存 |
| `Q4_HANG_PROBE=1` | 卡死诊断：prefill 等 60 s 没完成时，打印未完成的 kernel 并退出 |
| `Q4_FENCE_TIMEOUT_S` | fence 等待超时，默认 60 s |
| `Q4_MAX_QUEUE` | 排队上限，默认 16，超过返回 429 |
| `Q4_PF_DECODE_SHARE` | 多路时每个 prefill chunk 之后留给 decode 的时间比例，默认 0.5 |
| `Q4_SCHED_LOG=1` | 打印调度日志 |
| `Q4_CKPT_SLOTS` / `Q4_CKPT_EVERY` | prefix cache 的 checkpoint 槽数（默认 4）和间隔（默认 16384 token） |
| `Q4_MTP_POLICY=0` | 关闭投机步策略（按校准后的草稿接受概率决定出几个草稿） |
| `Q4_DRAFT_VOCAB=n` | 固定草稿词表大小（默认自动在 32768 和 131072 之间切换） |
| `Q4_LOOKUP=0` / `Q4_LOOKUP_N` | 关闭 prompt lookup 草稿 / 设置匹配长度（默认 3） |
