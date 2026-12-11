# qwen4_35b_a3b.rt

[English](README.md) | 中文

**qwen4_35b_a3b.rt** 是为 **Qwen4-35B-A3B** 在 Intel Panther Lake（Xe3）核显上专门写的推理引擎。

- **实现方式：** Rust + Level Zero + OpenCL C kernel（Linux 上用 ocloc 离线编译，Windows 上由驱动自带的 OpenCL 编译，同一套源码）。
- **两个平台：** Windows 11 笔记本上用 **MoE offload** 运行 int4 模型：最常用的路由专家常驻 GPU，其余从 NVMe 上的专家文件流式读取（见 [Windows 11（MoE offload）](#windows-11moe-offload)）；Linux 上所有权重常驻核显共享内存。
- **整步录制回放：** 整个 decode 步录成一条 command list，每步直接重放，类似 CUDA Graph。
- **CPU 分担：** CPU 计算一部分权重行，用来补 GPU 读带宽的不足。
- **服务：** 对外提供 OpenAI / Anthropic 兼容的 HTTP 服务，支持工具调用、思考内容、图像输入、MTP 投机解码、prefix cache，以及 8 路连续批处理。

![Q4RT Studio 在 Windows 11 上运行 qwen4_35b_a3b.rt](assets/qwen4_35b_a3b_rust.gif)

*模型：[palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4)（GPTQ int4，safetensors）。Q4RT Studio 在 Windows 11 笔记本（Arc B390）上运行，MoE offload。*

![Q4RT Studio 在 Windows 11 上运行 OpenVINO IR int4 checkpoint](assets/qwen4_35b_a3b_ov.gif)

*模型：[OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov)（OpenVINO IR，int4）。同一台笔记本、同样的设置。*

支持三种 checkpoint：

| 模型 | 量化 | 说明 |
|---|---|---|
| [intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP8-AutoRound) | 路由专家与 PLE 表为 MXFP8（E4M3 + E8M0，auto-round RTN），其余 BF16 | 主基线，输出过 golden gate（对 transformers 5.26 fp32 判定） |
| [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) | OpenVINO IR（NNCF，无校准数据）：语言模型和 MTP 的所有矩阵都是 int4 非对称 group 128（4 bit 权重 + fp16 scale + 4 bit zero point）；lm_head int8 非对称；embedding、PLE 表、视觉塔 int8 对称 | 直接读 IR，不做转换；只支持 MoE offload（`Q4_OFFLOAD=1`，在 Windows 11 上测试）；最快的 checkpoint（[OpenVINO int4](#openvino-int4)） |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | 路由专家为 GPTQ int4（group 128；较新的版本是 group 32，MoE offload 路径支持），MTP 专家与 PLE 表 BF16，其余 BF16 | 更快；输出与 FP8 语义一致，不保证逐字相同 |

三者都由原始模型 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 量化而来。下载后放在仓库的上一级目录，例如 `../Qwen4-35B-A3B-GPTQ-Int4`。

除了 int8 lm_head，不改任何权重精度。safetensors checkpoint 的 lm_head 在加载时按行量化成 int8，每行一个 fp32 scale。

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
│   ├── ovir/                   OpenVINO IR 读取：解析计算图，把张量映射到引擎的命名，int4 / int8 常量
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

Windows 11 的 Panther Lake 笔记本上，GPU 只能看到一部分系统内存（32 GB 的机器约 16.5 GiB），放不下 24.9 GB 的 int4 权重。设置 `Q4_OFFLOAD=1` 后，稠密权重和最常用的专家留在 GPU 上，其余专家按需从 NVMe 磁盘上的专家文件读取。默认情况下，decode 时还不在内存里的专家直接跳过、不再等待读盘；这样更快，但会改变输出（`Q4_EXPERT_SKIP_MISSING=0` 时输出与全常驻路径一致）。支持 int4 checkpoint（GPTQ 和 [OpenVINO int4](#openvino-int4)）。

要求和构建步骤见 [Windows 11（实测环境）](#windows-11实测环境) 和 [构建 / Windows 11](#windows-11)。

### 第一次运行

```bat
set Q4_OFFLOAD=1
rem 第一次启动会在模型旁边生成专家文件（q4rt_experts_int4.bin，18.6 GB）
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128
```

### 服务

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-GPTQ-Int4 --host 127.0.0.1 --port 8000
```

设置 `Q4_OFFLOAD=1` 后，server 默认 128K 上下文、MTP k=2 + prompt lookup，请求未指定 temperature 时按 greedy 处理。

### 性能（Arc B390 笔记本，32 GB LPDDR5x，GPTQ int4 group 32）

`q4rt decode` 默认配置，文档总结 prompt，生成 256 个 token，greedy：

| Prompt | 上下文 | 模式 | TTFT | TPOT |
|---|---|---|---:|---:|
| 1K | 8K | 普通 | 2.63 s | **48.1 ms**（20.8 tok/s） |
| 1K | 8K | MTP k=2 | 2.82 s | **27.1 ms**（36.9 tok/s） |
| 1K | 128K | 普通 | 2.79 s | **48.4 ms**（20.7 tok/s） |
| 1K | 128K | MTP k=2 | 3.40 s | **26.9 ms**（37.2 tok/s） |
| 4K | 8K | 普通 | 5.99 s | **49.8 ms**（20.1 tok/s） |
| 4K | 8K | MTP k=2 | 6.30 s | **30.0 ms**（33.3 tok/s） |
| 4K | 128K | 普通 | 6.35 s | **51.3 ms**（19.5 tok/s） |
| 4K | 128K | MTP k=2 | 6.70 s | **30.2 ms**（33.1 tok/s） |

```bat
set Q4_OFFLOAD=1
rem 普通模式：set Q4_MTP=0& set Q4_LOOKUP=0，并去掉 --mtp 2
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt_1k.txt --n 256 --prefill 1024 --mtp 2
```

### OpenVINO int4

引擎直接读取 OpenVINO IR 导出的 [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov)（`openvino_language_model.xml` / `.bin`、`openvino_mtp_model.*`、embedding 和 tokenizer 文件），不需要 OpenVINO 运行时，也不需要转换。用法和其他 checkpoint 一样传模型目录；根据 `openvino_language_model.xml` 自动识别格式。

- int4 稠密层按原样读取（4 bit 权重 + fp16 scale + 4 bit zero point，在 kernel 里精确反量化），每个 token 读约 2.3 GB；GPTQ checkpoint 的稠密层是 BF16，每个 token 读约 4.9 GB。
- lm_head 直接用 IR 里的 int8。GDN 短卷积权重在加载时转成 BF16（与 safetensors checkpoint 的存法相同）。
- 必须设置 `Q4_OFFLOAD=1`。第一次启动会在模型旁边生成专家文件 `q4rt_experts_ov_int4.bin`（17.2 GB）。
- 在 Windows 11 上测试过。图片输入（视觉塔）还没有在这个 checkpoint 上测试。

```bat
set Q4_OFFLOAD=1
target\release\q4rt.exe decode ..\Qwen4-35B-A3B-int4-ov --prompt "Write a haiku about the moon." --n 128
target\release\q4rt.exe serve ..\Qwen4-35B-A3B-int4-ov --host 127.0.0.1 --port 8000
rem 检查一个 IR 导出：张量映射和形状（--load 还会实际加载）
target\release\q4rt.exe ov-inspect ..\Qwen4-35B-A3B-int4-ov
```

性能（与上面 GPTQ 的表同样的设置）：

| Prompt | 上下文 | 模式 | TTFT | TPOT |
|---|---|---|---:|---:|
| 1K | 8K | 普通 | 2.18 s | **23.6 ms**（42.4 tok/s） |
| 1K | 8K | MTP k=2 | 1.86 s | **19.0 ms**（52.6 tok/s） |
| 1K | 128K | 普通 | 1.84 s | **23.8 ms**（42.0 tok/s） |
| 1K | 128K | MTP k=2 | 1.99 s | **19.0 ms**（52.6 tok/s） |
| 4K | 8K | 普通 | 4.74 s | **24.7 ms**（40.5 tok/s） |
| 4K | 8K | MTP k=2 | 5.04 s | **20.4 ms**（49.0 tok/s） |
| 4K | 128K | 普通 | 5.05 s | **26.1 ms**（38.3 tok/s） |
| 4K | 128K | MTP k=2 | 5.45 s | **20.9 ms**（47.8 tok/s） |

### 准确率与跳过 SSD 专家

通过 server 默认配置（128K 上下文、MTP k=2、greedy、关闭 thinking）测 GSM8K（test 前 200 题）和 MMLU（在 test 集上均匀抽样 300 题）：

| Checkpoint | 不在内存里的专家 | GSM8K | MMLU |
|---|---|---:|---:|
| GPTQ int4 | 读盘（`Q4_EXPERT_SKIP_MISSING=0`） | 192 / 200 | 213 / 300 |
| GPTQ int4 | 跳过（默认） | 122 / 200 | 211 / 300 |
| OpenVINO int4 | 读盘（`Q4_EXPERT_SKIP_MISSING=0`） | 177 / 200 | 208 / 300 |
| OpenVINO int4 | 跳过（默认） | 181 / 200 | 208 / 300 |

- 只有缺的专家很多时，跳过才会损失准确率。OpenVINO checkpoint 在 server 的 128K 配置下每层有 164/256 个专家常驻 GPU，每 token 的 320 次专家调用里只跳过几次（每层 184 个常驻时实测 1.75 次），测不出损失。GPTQ checkpoint 的稠密层是 BF16，每层只能常驻 109/256 个专家，每 token 跳过约 27 次（每层 107 个常驻时实测 27.5 次），GSM8K 这类长回答开始出错。
- 用 GPTQ checkpoint 做数学、代码等需要长而精确的回答时，设置 `Q4_EXPERT_SKIP_MISSING=0`。
- 所有专家都读盘时，OpenVINO checkpoint 的分数低于 GPTQ（GSM8K 177 vs 192）；它的导出对所有矩阵都用了无校准的 int4。

### 选项

| 变量 | 默认 | 说明 |
|---|---|---|
| `Q4_OFFLOAD=1` | 关 | 开启 MoE offload（int4） |
| `Q4_EXPERT_GPU_RATIO` | 自动 | 每层放在 GPU 上的专家比例（0–1）；默认按 GPU 内存放到最多 |
| `Q4_EXPERT_CACHE_GB` | 2.5 | 从磁盘读入的专家的缓存大小 |
| `Q4_GPU_MARGIN_GB` | 0.1 | 留出的 GPU 内存（有其他程序用 GPU 时调大） |
| `Q4_EXPERT_SKIP_MISSING=0` | 开 | 不跳过不在内存里的专家，等它读完：输出精确，decode 更慢 |
| `Q4_KV_CPU` | 自动 | `1` / `0`：KV cache 放 CPU / GPU 内存；默认 32K 及以上上下文放 CPU 内存 |
| `Q4_EXPERT_FILE` | 模型旁边 | 专家文件路径 |
| `Q4_EXPERT_HEAT_OUT` | | 记录你的 prompt 用到哪些专家，之后启动时优先把它们放在 GPU 上 |
| `Q4_VISION=1` | offload 下关闭 | 加载视觉塔（图片输入） |

### 监控

Studio 的监控面板显示专家调用的来源（GPU、缓存、磁盘），包括总体和每层的分布。

---

## Linux：最佳性能（实测）

单请求，开启 `--split`（CPU+GPU split）：

| 场景 | int4 | FP8 |
|---|---:|---:|
| 普通 decode（短上下文） | **40.3 ms（24.8 tok/s）** | 45.0 ms（22.2 tok/s） |
| MTP k=2（代码） | **24.2 ms（41 tok/s）** | 27.5 ms |
| MTP k=2（写作） | 31.1–32.3 ms | 34.2–34.8 ms |
| TTFT，1.2K / 4.9K prompt | 0.85 s / 3.40 s | 0.90 s / 3.37 s |

`--slots 8`（int4）时 8 个并发请求合计 82.8 tok/s。GPU 内存中的权重：int4 24.9 GB，FP8 40.7 GB。

---

## Linux：快速开始

下面的命令以 Linux 为例。Windows 上先 `set Q4_OFFLOAD=1`，可执行文件是 `target\release\q4rt.exe`（见 [Windows 11（MoE offload）](#windows-11moe-offload)）；HTTP 接口、命令行参数和 Studio 两边相同。

### 启动服务

```bash
./target/release/q4rt serve ../Qwen4-35B-A3B-GPTQ-Int4 \
    --port 8011 --split --slots 8 --mtp 2 --default-temperature 0
```

加载约 30 s，之后日志打印 `ready: ...`。FP8 模型把路径换成 `../Qwen4-35B-A3B-MXFP8-AutoRound`。

`serve` 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--port` / `--host` | 8000 / 0.0.0.0 | 监听地址 |
| `--max-ctx` | 65536（`Q4_OFFLOAD=1` 时 131072） | 最大上下文 |
| `--prefill` | 2048 | prefill chunk 大小（token） |
| `--mtp` | 2 | greedy 请求的 MTP 草稿数；0 = 关闭 |
| `--split` | 关 | CPU+GPU split；Linux 上建议开启 |
| `--slots` | 1 | 并发序列数，最多 8 |
| `--default-temperature` | 1.0（`Q4_OFFLOAD=1` 时为 0） | 请求未指定 temperature 时使用的值；0（greedy）才能用 MTP |
| `--served-name` | qwen4-35b-a3b | `/v1/models` 返回的模型名 |

### 调用

```bash
curl http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "用 Python 写一个堆排序"}],
  "temperature": 0, "stream": true
}'
```

| 接口 | 说明 |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat：流式、工具调用、思考内容、图片、logprobs |
| `POST /v1/completions` | 文本补全 |
| `POST /v1/messages` | Anthropic Messages API |
| `GET /v1/models`、`GET /health` | 模型列表；健康检查（加载中返回 503） |
| `GET /v1/metrics` | 给监控面板用的服务状态 |
| `POST /tokenize`、`POST /detokenize` | 分词与反分词 |

思考强度：设置 `reasoning_effort`（none / low / medium / high / xhigh），或 `chat_template_kwargs.enable_thinking=false`。

### 命令行

```bash
# 一次 greedy 生成，打印 ms/token
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt "Write a haiku about the moon." --n 128 --split

# 长 prompt + MTP
./target/release/q4rt decode ../Qwen4-35B-A3B-GPTQ-Int4 --prompt-file prompt.txt --n 300 --mtp 2 --split
```

### 桌面客户端：Q4RT Studio

`studio/` 是配套的桌面应用（Tauri 2 + React），有聊天、Agent 模式、监控面板和技能页。在设置里填服务地址（OpenAI 兼容 URL，如 `http://<server>:8011/v1`）。Windows 上用一键安装包 `Q4RT-Studio-OneClick-windows-x64.exe`，不需要管理员权限；构建和安装见 `studio/README.md`。

---

## 精度回归（golden）

`golden/` 里是 transformers 5.26 对 21 个 prompt 的参考输出。用 FP8 checkpoint 检查：

```bash
./target/release/q4rt decode ../Qwen4-35B-A3B-MXFP8-AutoRound --golden golden/*.bf16.json > golden.jsonl
```

每行给出翻转的 token 数（`wrong`）和相对 fp32 的 top-5 logit 偏差；两项都不超过 transformers bf16 的 1.1 倍即为通过。重新生成 golden 的脚本在 `tools/oracle/`。

---

## 常用环境变量

| 变量 | 说明 |
|---|---|
| `Q4_KV8=1` | 8-bit KV cache：KV 内存减半，支持 1M 上下文（`Q4_OFFLOAD=1` 时默认开启） |
| `Q4_LOOKUP=0` | 关闭 prompt lookup 草稿 |
| `Q4_MAX_QUEUE` | 队列上限，默认 16，超过返回 429 |
