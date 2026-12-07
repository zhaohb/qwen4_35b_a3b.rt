#!/bin/bash
# Oracle venv for qwen4_35b_a3b.rt (plan 4.4): transformers 5.26.0 + torch-cpu; vLLM 0.34.0 source for reference.
set -euo pipefail
# behind a proxy, export https_proxy / http_proxy before running
R=${R:-$(cd "$(dirname "$0")/../../.." && pwd)}   # the directory that holds this repo and the models
UV=${UV:-uv}   # standalone uv binary
$UV python install 3.12
$UV venv --python 3.12 $R/oracle-venv
. $R/oracle-venv/bin/activate
$UV pip install --index-url https://download.pytorch.org/whl/cpu torch
$UV pip install "transformers==5.26.0" tiktoken safetensors numpy accelerate xgrammar
mkdir -p $R/ref/vllm-0.34.0 && cd $R/ref/vllm-0.34.0
$UV pip install -q pip
python -m pip download -q --no-deps "vllm==0.34.0" -d .
for w in *.whl; do python -m zipfile -e "$w" src; done
python -c "import torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__); from transformers import AutoConfig; import transformers.models.qwen4_moe as q; print(\"qwen4_moe ok\", q.__file__)"
ls src/vllm/model_executor/models | grep -i qwen4
