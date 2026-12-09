# qwen4_35b_a3b.rt

[English](README.md) | 中文

**qwen4_35b_a3b.rt** 是为 **Qwen4-35B-A3B** 在 Intel Panther Lake（Xe3）核显上专门写的推理引擎。

- **实现方式：** Rust + Level Zero + OpenCL C kernel（Linux 上用 ocloc 离线编译，Windows 上由驱动自带的 OpenCL 编译，同一套源码）。
- **两个平台：** Windows 11 笔记本上用 **MoE offload** 运行 int4 模型：最常用的路由专家常驻 GPU，其余从 NVMe 上的专家文件流式读取（见 [Windows 11（MoE offload）](#windows-11moe-offload)）；Linux 上所有权重常驻核显共享内存。
- **整步录制回放：** 整个 decode 步录成一条 command list，每步直接重放，类似 CUDA Graph。
- **CPU 分担：** CPU 计算一部分权重行，用来补 GPU 读带宽的不足。
- **服务：** 对外提供 OpenAI / Anthropic 兼容的 HTTP 服务，支持工具调用、思考内容、图像输入、MTP 投机解码、prefix cache，以及 8 路连续批处理。

![Q4RT Studio 在 Windows 11 上运行 qwen4_35b_a3b.rt](assets/qwen4_35b_a3b_rust.gif)

*Q4RT Studio 在 Windows 11 笔记本（Arc B390，int4 + MoE offload）上运行 qwen4_35b_a3b.rt。*

支持两种 checkpoint：

| 模型 | 量化 | 说明 |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | 路由专家与 PLE 表为 MXFP8（E4M3 + E8M0，auto-round RTN），其余 BF16 | 主基线，输出过 golden gate（对 transformers 5.26 fp32 判定） |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | 路由专家为 GPTQ int4（group 128；较新的版本是 group 32，MoE offload 路径支持），MTP 专家与 PLE 表 BF16，其余 BF16 | 更快；输出与 FP8 语义一致，不保证逐字相同 |

两者都由原始模型 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 量化而来。下载后放在仓库的上一级目录，例如 `../Qwen4-35B-A3B-GPTQ-Int4`。

除了 int8 lm_head，不改任何权重精度。int8 lm_head 在加载时按行量化，每行一个 fp32 scale。

---

## 硬件与软件要求

支持两个平台。**Windows 11** 上通过 MoE offload 运行 int4 checkpoint（见[下文](#windows-11moe-offload)），适合 GPU 可见内存较小的机器。**Linux** 上所有权重常驻 GPU 可见内存，两种 checkpoint 和全部功能都能用。下面两张表是本 README 中所有数据的实测环境：列出的是测试过的版本，不是最低版本。

两者共同的要求：**Intel Panther Lake（Xe3）核显**。kernel 用到 bf16/fp16 DPAS 和 2D block IO，按 `-device ptl` 编译；其他 GPU 未测试。内存带宽直接决定 decode 速度。

### Windows 11（实测环境）

| 项目 | 实测版本 |
|---|---|
| 机器 | Core Ultra X7 358H 笔记本，Arc B390 核显，32 GB LPDDR5x-9600（GPU 可见约 16.5 GiB） |
| 操作系统 | Windows 11 家庭版 26H2（build 26300） |
| GPU 驱动 | Intel Arc 显卡驱动 **32.0.101.8509**（自带 Level Zero loader `ze_loader.dll` 和构建时使用的 OpenCL 编译器；Windows 上没有 ocloc） |
| Level Zero SDK | [oneapi-src/level-zero releases](https://github.com/oneapi-src/level-zero/releases) 中的 `level-zero-win-sdk-1.28.2.zip`（头文件和 `ze_loader.lib`） |
| C++ 工具链 | Visual Studio Build Tools 2026（**18.2**），工作负载"使用 C++ 的桌面开发"：MSVC **14.50.35717**，Windows SDK **10.0.26100.0** |
| bindgen | libclang **18.1.1**，`pip install libclang` 安装（Python 3.13） |
| Rust | **1.100.1**（MSVC 主机 `x86_64-pc-windows-msvc`），由 `rust-toolchain.toml` 固定；rustup 1.29.1 |
| 磁盘 | NVMe，模型旁边留约 19 GB 放专家文件（18.6 GB） |
| 模型 | 仅 int4（FP8 专家大一倍） |

### Linux（实测环境）

| 项目 | 实测版本 |
|---|---|
| 机器 | Core Ultra X7 368H，Arc B390 核显，96 GB LPDDR5x-10667 |
| 内存需求 | int4：GPU 约 33 GB（权重 24.9 GB + 8 路 KV 8 GB），另需约 41 GB 页缓存放 PLE 表；FP8：权重 40.7 GB |
| CPU split | `--split` 用 AVX2；CPU 核数和内存带宽越少，收益越小 |
| 操作系统 / 内核 | Ubuntu 26.04 LTS，Linux 7.0.2，内核自带的 `xe` 驱动 |
| GPU 运行时 | Intel compute-runtime **26.14.37833.4**：`libze-intel-gpu1`、`libze-intel-gpu-dev`、`intel-opencl-icd`、`intel-ocloc`、`intel-ocloc-dev` |
| GPU 编译器 | IGC **2.32.7**（`libigc2`、`libigc-tools`、`libigc-dev`），gmmlib **22.10.0**（`libigdgmm12`、`libigdgmm-dev`） |
| Level Zero | loader 和头文件 **1.28.2**（`libze1`、`libze-dev`） |
| bindgen | libclang **21.1.8**（`libclang1-21`） |
| C 工具链 | gcc **15.2**（`build-essential`；构建时从 gcc 取 C 头文件） |
| Rust | **1.100.1**，由 `rust-toolchain.toml` 固定（rustup 1.29.3 自动安装）；依赖版本由 `Cargo.lock` 固定 |
| 权限 | 用户在 `render` 组（访问 `/dev/dri/renderD*`） |

Ubuntu 26.04 自带源里的 compute-runtime 是 26.05，我们没有测试过；上面的版本来自 [intel/compute-runtime releases](https://github.com/intel/compute-runtime/releases)（每个 release 列出了配套的 IGC 和 gmmlib 版本）和 [oneapi-src/level-zero releases](https://github.com/oneapi-src/level-zero/releases)。

---

## 构建

第一次构建会编译所有 kernel 变体，需要一些时间。kernel 按内容缓存，缓存键里包含编译器版本。

### Windows 11

1. 安装 Intel Arc 显卡驱动，以及 Visual Studio Build Tools，勾选"使用 C++ 的桌面开发"（含 MSVC 和 Windows SDK）。
2. 用 `rustup-init.exe` 安装 Rust（默认主机 `x86_64-pc-windows-msvc`）。
3. 解压 `level-zero-win-sdk-1.28.2.zip`，例如到 `C:\level-zero-sdk`（里面有 `include\` 和 `lib\`）。
4. 安装 libclang：`pip install libclang`；`libclang.dll` 在 `<python>\Lib\site-packages\clang\native`。
5. 在普通 `cmd` 窗口中构建：

```bat
set Q4_ZE_SDK=C:\level-zero-sdk
set LIBCLANG_PATH=C:\path\to\python\Lib\site-packages\clang\native
cd qwen4_35b_a3b.rt
tools\build_windows.cmd
target\release\q4rt.exe probe info
```

`tools\build_windows.cmd` 用 vswhere 找到最新的 Build Tools，加载 x64 MSVC 环境（`vcvars64.bat`），然后执行 `cargo build --release`（额外参数原样传给 cargo）。kernel 用和 Linux 相同的 `.cl` 源码，由驱动自带的 OpenCL 编译器编译。产物是 `target\release\q4rt.exe`；运行模型需要 `Q4_OFFLOAD=1`（见后面几节）。

### Linux

```bash
# 1. GPU 软件栈：compute-runtime 26.14、IGC 2.32.7、gmmlib 22.10.0、Level Zero 1.28.2（从上面的 release 页面下载 .deb 安装），然后
sudo apt install build-essential libclang1-21 curl
sudo usermod -aG render $USER                      # 之后重新登录

# 2. Rust（rustup；第一次调用 cargo 时自动安装固定的 1.100.1）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# 3. 构建
cd qwen4_35b_a3b.rt
~/.cargo/bin/cargo build --release                 # 生成 target/release/q4rt（kernel 用 ocloc -device ptl 编译）
./target/release/q4rt probe info                   # 打印引擎看到的 GPU
```

---

## 项目目录

```text
qwen4_35b_a3b.rt/
├── Cargo.toml, Cargo.lock      Rust workspace；依赖版本已锁定
├── rust-toolchain.toml         固定的 Rust 工具链（1.100.1）
├── crates/
│   ├── cli/                    q4rt 可执行文件：decode、serve、probe；golden 校验
│   ├── server/                 OpenAI / Anthropic 兼容的 HTTP 服务：调度、slot、/v1/metrics
│   ├── runtime/                引擎本体：权重、录制回放的 decode 步、prefill、MTP 和 draft 策略、
│   │   │                       prefix cache、CPU+GPU split、视觉塔、KV 放 CPU 内存（kvcpu.rs）
│   │   └── offload/            MoE offload：专家文件和热度文件（store）、T0 / T1 分层（cache）、
│   │                           无缓冲读盘（io）、下一层专家预测（predict）、GPU 预算（budget）
│   ├── kernels/                build.rs 编译 kernels/（Linux 用 ocloc，Windows 用驱动自带的 OpenCL）
│   ├── loader/                 safetensors checkpoint 读取、张量清单检查
│   ├── model/                  从 config.json 读取模型结构
│   ├── tokenizer/              Qwen4 分词器、chat 模板、回复解析（思考内容、工具调用）
│   ├── vision/                 视觉塔的图像预处理
│   ├── ze/                     Level Zero 的安全封装（引擎所有 unsafe 代码都在这里）
│   └── ze-sys/                 Level Zero 原始绑定（bindgen）
├── kernels/                    OpenCL C kernel，Linux 和 Windows 共用
│   ├── decode/  prefill/       decode 步和分块 prefill
│   ├── moe/                    路由专家（int4 / FP8，DPAS；_t 版本通过 offload 地址表读专家）
│   ├── mtp/  vision/           MTP 头和视觉塔
│   ├── include/                公共头文件
│   └── probe/                  硬件探针（q4rt probe）
├── assets/                     README 用到的图片
├── golden/                     transformers 参考输出，用于精度回归
├── tests/p5/                   服务端测试：OpenAI / Anthropic API、批处理、agent 循环、压力、视觉
├── tools/
│   ├── build_windows.cmd       Windows 构建脚本（MSVC 环境 + cargo）
│   └── oracle/                 transformers oracle：生成 golden、分词 / chat / 解析一致性检查
├── studio/                     Q4RT Studio 桌面客户端（Tauri 2 + React），见 studio/README.md
└── LICENSE, NOTICE, THIRD_PARTY.md
```

---

## Windows 11（MoE offload）

Windows 11 的 Panther Lake 笔记本上，GPU 只能看到一部分系统内存（32 GB 的机器约 16.5 GiB），放不下 24.9 GB 的 int4 权重。设置 `Q4_OFFLOAD=1` 后，稠密权重、int8 lm_head 和 KV cache 留在 GPU 上，路由专家分成三层：

- **T0：** 每层最常用的专家常驻 GPU，前两层以及开 MTP 时的 MTP 层（前面没有层可以用来预测）的专家全部常驻。大小在启动时按 GPU 预算算出（Level Zero 全局内存和 DXGI 预算，减去其他占用和余量），专家按热度文件排序。
- **T1：** 其余专家的槽位缓存，默认 2.5 GB，用 ARC 管理（最近列表 + 频率列表），反复使用的专家不会被一次性的预取和 prompt 扫描挤掉。
- **T2：** 磁盘上的专家文件（`q4rt_experts_int4.bin`，含 MTP 层共 18.6 GB），用无缓冲 I/O 读取，页缓存不增长。

MoE kernel 通过每层一张地址表读专家，所以输出与全常驻路径**逐字节一致**，变的只是权重存放的位置。decode 时每层的路由结果交给一个主机线程，由它填地址表，并预取下一层预测会用到的专家；prefill 按层处理所有 chunk，每个冷专家每个 prompt 只读一次。offload 下 MTP、prompt lookup 和多 slot 批处理都能用。只支持 int4 checkpoint（FP8 专家大一倍）。

要求和构建步骤见 [Windows 11（实测环境）](#windows-11实测环境) 和 [构建 / Windows 11](#windows-11)。

### 第一次运行

```bat
set Q4_OFFLOAD=1
rem 第一次启动会在模型旁边写出 q4rt_experts_int4.bin 和 .meta（布局、指纹、校验和）
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128

rem 可选：用自己的 prompt 统计专家使用情况，之后启动时 T0 按这个热度文件排序
set Q4_EXPERT_HEAT_OUT=..\Qwen4-35B-A3B-GPTQ-Int4\q4rt_expert_heat.bin
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300
set Q4_EXPERT_HEAT_OUT=
```

专家文件只写一次。每次启动都会用 `.meta` 对照模型，模型变了就重写；读专家时逐条核对校验和。

### 服务

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-GPTQ-Int4 --host 127.0.0.1 --port 8000
```

设置 `Q4_OFFLOAD=1` 后，server 的默认值就是实测最优的配置：**128K 上下文**（`--max-ctx 131072`，8-bit KV）、T1 2.5 GB、GPU 余量 0.1 GB、prefill chunk 1024、MTP k=2 + prompt lookup，请求未指定 temperature 时按 greedy 处理（`--default-temperature 0`）。上下文不小于 32K 时，KV cache（8-bit）默认放在 CPU 内存，原本占用的 GPU 预算留给 T0：128K 下 server 每层常驻 113/256 个专家（另加第 0、1 层全部常驻）；如果 KV 放在 GPU 上（`Q4_KV_CPU=0`），2.0 GB 的 KV 会让 T0 降到每层约 90 个。`--slots 4` 与 Linux 上用法相同。

### 性能（Arc B390 笔记本，32 GB LPDDR5x，int4 group 32）

**1K 和 4K prompt 的最佳实测性能。** 用 `q4rt decode` 跑文档总结 prompt，生成 256 个 token，greedy，取最好的一次：

| Prompt | 模式 | TTFT | TPOT | T0（每层常驻专家） |
|---|---|---:|---:|---|
| 1K（1020 token） | 普通 | 2.39 s | **58.4 ms**（17.1 tok/s） | 130 / 256 = 51%，第 0、1 层全部 256 个 |
| 1K | MTP k=2 + prompt lookup | 2.56 s | **38.2 ms**（26.2 tok/s） | 125 / 256 = 49%，第 0、1 层全部 256 个 |
| 4K（4094 token） | 普通 | 5.28 s | **60.8 ms**（16.4 tok/s） | 130 / 256 = 51%，第 0、1 层全部 256 个 |
| 4K | MTP k=2 + prompt lookup | 5.56 s | **43.5 ms**（23.0 tok/s） | 125 / 256 = 49%，第 0、1 层全部 256 个 |
| 1K，128K 上下文（server 默认） | MTP k=2 + prompt lookup | 2.70 s | **41.8 ms**（23.9 tok/s） | 117 / 256 = 46%，第 0、1 层全部 256 个；KV 在 CPU 内存 |
| 4K，128K 上下文 | MTP k=2 + prompt lookup | 5.98 s | **45.4 ms**（22.0 tok/s） | 117 / 256 = 46%，第 0、1 层全部 256 个；KV 在 CPU 内存 |

长 prompt 想要最短 TTFT，用 `Q4_EXPERT_CACHE_GB=1.5 Q4_GPU_MARGIN_GB=0.2` 加 `--prefill 2048`：4K 为 **4.71 s**（此时 TPOT 为 64.5 ms）。每行交替跑 3 轮取最好的一次，每次输出都相同；8K 是 `q4rt decode` 的默认上下文，128K 是 server 的默认上下文。

**跳过不在内存里的专家（`Q4_EXPERT_SKIP_MISSING=1`，实验功能，默认关闭，会改变输出）。** 打开开关后同样的测试，每格跑 2 次取最好；TTFT 不变（prefill 仍然精确）：

| Prompt | 上下文 | 普通 | MTP k=2 + prompt lookup |
|---|---|---:|---:|
| 1K | 8K | **53.3 ms**（18.8 tok/s） | **30.6 ms**（32.7 tok/s） |
| 4K | 8K | **56.4 ms**（17.7 tok/s） | **34.2 ms**（29.2 tok/s） |
| 1K | 128K | **53.7 ms**（18.6 tok/s） | **31.8 ms**（31.4 tok/s） |
| 4K | 128K | **57.5 ms**（17.4 tok/s） | **35.4 ms**（28.2 tok/s） |
| 短 prompt（haiku） | 8K | 50.3 ms（19.9 tok/s） | 32.0 ms（31.2 tok/s） |

decode 不再等待读 SSD：比精确路径普通 decode 快 7–10%，MTP 快 20–22%；MTP 接受率保持在 0.72–0.82。生成几十个 token 后文字就与精确输出不同；所试样例（总结、数学、代码）的答案都正确，但还没有做质量评测。通过 server 运行时（128K，加载了视觉塔，T0 更小），短对话预热后约 34–37 ms/token。

**这些测试的配置：**

| 项目 | 设置 |
|---|---|
| 变量 | `Q4_OFFLOAD=1`（T1 2.5 GB 和 GPU 余量 0.1 GB 是它的默认值），`--prefill 1024`，`q4rt decode` 的 8192 位置上下文；普通模式另加 `Q4_MTP=0 Q4_LOOKUP=0`，MTP 模式加 `--mtp 2` |
| T0 | 启动时按 GPU 预算自动计算（Level Zero 报告 17.68 GB，加载后用了 17.30 GB），按热度文件排序；热度文件用 `Q4_EXPERT_HEAT_OUT` 在 12 个混合 prompt（代码、中英文写作、问答）上统计 |
| T1 | 1412 个槽位，2.50 GB，ARC 淘汰策略（prompt 的 chunk 按扫描处理） |
| 预取 | 按行预测（decode，以及 MTP verify 和 batch 的每一行）：下一层的前 12 个和再下一层的前 4 个专家；MTP 层按 token 记忆表预取；交接要等的读盘排在预取前面；4 个 I/O 线程 |
| Prefill | 按层分组（每个冷专家每个 prompt 只读一次），PLE 行在后台读取 |
| KV cache | 8-bit（KV8，offload 下默认开启）；8K 时放在 GPU（0.12 GB），32K 及以上默认放在 CPU 内存（128K 占 1.57 GB 主机内存） |
| MTP | k=2，开启 prompt lookup 和校准过的步数策略；接受率 0.80（1K）/ 0.73（4K） |
| 关闭 | 视觉塔，CPU split（CPU 和 GPU 共用内存总线，没有收益） |
| 等待读盘（decode 阶段，1K 普通） | 每 token 交接时读盘 4.3 次，等待 5.9 ms；第 0、1 层没有缺页 |

默认的 GPU 余量 0.1 GB 离 GPU 上限很近；如果还有其他程序在用 GPU，请设 `Q4_GPU_MARGIN_GB=0.2` 或更大。

```bat
set Q4_OFFLOAD=1
rem 普通模式
set Q4_MTP=0& set Q4_LOOKUP=0
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024
rem MTP 模式
set Q4_MTP=& set Q4_LOOKUP=
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024 --mtp 2
```

**短 prompt 和长上下文：**

| 场景 | 数值 |
|---|---:|
| 短 prompt（haiku），普通 decode | 52.7 ms/token（19.0 tok/s） |
| 短 prompt（haiku），MTP k=2 + prompt lookup | 40.3 ms/token |
| 128K 上下文（KV 在 GPU） | 63 ms/token |
| 256K 上下文，`Q4_KV_CPU=1` | 58.2 ms/token |
| 1M 上下文，`Q4_KV_CPU=1` | 88.2 ms/token（KV 占 11.4 GB 主机内存） |

KV 放在 GPU 上时 256K 仍放得下（T0 变小，约 80 ms/token），512K 放不下。`Q4_KV_CPU=1` 把整个 KV cache（8-bit）放在普通 CPU 内存里，每层只把需要的行拷进 GPU 上的 staging buffer，T0 大小不受影响，输出逐字节一致。

### 选项

| 变量 | 默认 | 说明 |
|---|---|---|
| `Q4_OFFLOAD=1` | 关 | 打开 MoE offload（int4） |
| `Q4_EXPERT_GPU_RATIO` | 自动 | T0 中专家的比例（0–1）；默认取预算能放下的最大值 |
| `Q4_GPU_MARGIN_GB` | 0.1 | 计算 T0 时留出的 GPU 内存余量（有其他程序用 GPU 时调大） |
| `Q4_EXPERT_CACHE_GB` | 2.5 | T1 槽位缓存大小（1.5 时 TTFT 更快，decode 慢约 2 ms/token） |
| `Q4_EXPERT_PREFETCH` | 12 | 每行为下一层预测并预取的专家数 |
| `Q4_EXPERT_PREFETCH2` | 4 | 每行为再下一层预测并预取的专家数 |
| `Q4_EXPERT_PREFETCH_ROWS` | 2 | MTP verify / batch：每层最多读取几行的合并候选 |
| `Q4_EXPERT_CACHE_POLICY` | arc | T1 淘汰策略：`arc` 或 `lru` |
| `Q4_EXPERT_T0_FULL` | 2 | 专家全部放进 T0 的前几层（预算小时自动减少） |
| `Q4_EXPERT_T0_FULL_MTP=0` | 开 | 开 MTP 时不再把 MTP 层的专家全部放进 T0 |
| `Q4_EXPERT_SKIP_MISSING=1` | 关 | **实验功能，会改变输出**：decode / verify / batch 时，不在 T0、也没有已读完 T1 槽位的专家直接跳过，不读 SSD（输出按 0 计，其余路由权重乘以 1 /（1 − 它的权重））。不再等待读盘，prompt 的 prefill 仍然精确。实测普通 decode 快 7–10%，MTP 快 20–22%（见性能一节）；所试样例的答案都正确，但文字与精确输出不同 |
| `Q4_EXPERT_TOKEN_MEMO=0` | 开 | 关闭按 token 记忆、预取前两层和 MTP 层专家的功能 |
| `Q4_EXPERT_IO_THREADS` | 4 | 读专家的线程数 |
| `Q4_EXPERT_FILE` | 模型旁边 | 专家文件路径 |
| `Q4_EXPERT_HEAT` / `Q4_EXPERT_HEAT_OUT` | 专家文件旁的 `q4rt_expert_heat.bin` | T0 排序用的热度文件 / `decode` 运行后写出的热度文件 |
| `Q4_EXPERT_VERIFY=0` | 开 | 读专家时不核对校验和 |
| `Q4_PF_GROUP` | 自动 | prefill 每组的层数（默认按 T1 大小算） |
| `Q4_PF_GROUP_TOKENS` | 16384 | prefill 超级块的 token 数（更长的 prompt 会切开） |
| `Q4_KV_CPU` | 自动 | `1`：KV cache 放在 CPU 内存，`0`：放在 GPU；默认在上下文不小于 32K 且空闲物理内存放得下时放在 CPU 内存 |
| `Q4_KV_CPU_STAGE` | 65536 | 每层 GPU staging buffer 的行数 |
| `Q4_KV_CPU_CHECK=1` | 关 | 把 staging 中的 KV 与主机上的副本对比（调试用） |
| `Q4_MTP=0` | 开 | 不加载 MTP 层（腾出它的专家占用的预算） |
| `Q4_VISION=1` | offload 时关 | 加载视觉塔 |

### 监控

Studio 的监控面板有 **MoE offload** 一节（数据来自 `/v1/metrics` 和 `/v1/metrics/experts`）：专家调用分别来自哪里（T0、T1、预取、读盘），整体和每层的占比，等待读盘的时间，以及"层 × 专家"的热力图，显示使用次数和当前所在层级。

---

## Linux：最佳性能（实测）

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

## Linux：快速开始

下面的命令以 Linux 为例。Windows 上先 `set Q4_OFFLOAD=1`，可执行文件是 `target\release\q4rt.exe`（见 [Windows 11（MoE offload）](#windows-11moe-offload)）；HTTP 接口、命令行参数和 Studio 两边相同。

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
| `--max-ctx` | 65536（`Q4_OFFLOAD=1` 时 131072） | 最大上下文（多 slot 时按 KV 池大小均分给每路） |
| `--prefill` | 2048 | prefill 的 chunk 大小（token） |
| `--mtp` | 2 | greedy 请求每次 verify 的 MTP 草稿数，0 = 关 |
| `--split` | 关 | CPU+GPU split，建议打开 |
| `--slots` | 1 | 并发路数，最多 8 |
| `--kv-pool-gb` | 0（自动） | 多 slot 的 KV 池大小：int4 默认 8 GB，FP8 默认 12 GB |
| `--default-temperature` | 1.0（`Q4_OFFLOAD=1` 时为 0） | 请求未指定 temperature 时用的值，设成 0 可以用上 MTP |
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
| `Q4_KV8=1` | 8-bit KV（Q8_0），KV 减半，可以开到 1M 上下文。`Q4_OFFLOAD=1` 时默认开启（`Q4_KV8=0` 强制 BF16 KV） |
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
