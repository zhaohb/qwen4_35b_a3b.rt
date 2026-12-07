"""Golden oracle for qwen4_35b_a3b.rt (plan 4.4).

Runs transformers 5.26.0 `modeling_qwen4_moe` (eager attention, pure-torch gated delta rule) on the CPU with
the checkpoint's weights, without materialising the two huge tensors:
  * routed experts stay MXFP8 in the mmap'd shards and only the experts a token routes to are dequantised
    (E4M3 x 2^(E8M0-127), exact in bf16) inside a module that performs the reference experts' exact ops;
  * the 21 GB PLE n-gram table is read row by row from the shards (same exact dequantisation).
Everything else is the unmodified transformers model with the checkpoint's BF16 weights.
Numerics: dequantised weights, BF16 activations (weight-only semantics, = the engine's).

    oracle-venv/bin/python tools/oracle/qwen4_oracle.py selfcheck <model_dir>
    oracle-venv/bin/python tools/oracle/qwen4_oracle.py golden <model_dir> <out_dir> [--dtype bf16|fp32] [--only NAME]
"""
import argparse, copy, json, math, os, struct, sys, time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

E4M3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()  # exact value of every code


class Shards:
    """Tensor directory of all shards (from the safetensors headers) with numpy memmaps for raw reads."""

    def __init__(self, model_dir):
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.dir, self.where, self.maps = model_dir, {}, {}
        for fname in sorted(set(idx.values())):
            path = os.path.join(model_dir, fname)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.where[k] = (path, 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])

    def raw(self, name):
        """Zero-copy view of a tensor's bytes; one mmap per shard file."""
        path, off, dtype, shape = self.where[name]
        np_dt = {"BF16": np.uint16, "F8_E4M3": np.uint8, "U8": np.uint8, "I64": np.int64, "F32": np.float32}[dtype]
        if path not in self.maps:
            self.maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        n = int(np.prod(shape)) * np.dtype(np_dt).itemsize
        return self.maps[path][off:off + n].view(np_dt).reshape(shape), dtype

    def tensor(self, name):
        a, dtype = self.raw(name)
        t = torch.from_numpy(np.array(a))
        if dtype == "BF16":
            return t.view(torch.bfloat16)
        return t

    def fp8_dequant(self, name, rows=None):
        """E4M3 weight [R, C] with U8 E8M0 scales [R, C/32] -> exact bf16 (optionally a set of rows)."""
        w, _ = self.raw(name)
        s, _ = self.raw(name + "_scale")
        if rows is not None:
            w, s = w[rows], s[rows]
        w = torch.from_numpy(np.ascontiguousarray(w)).view(torch.float8_e4m3fn).float()  # exact, vectorised
        scale = torch.pow(2.0, torch.from_numpy(np.ascontiguousarray(s)).float() - 127.0)
        out = (w.view(*w.shape[:-1], -1, 32) * scale.unsqueeze(-1)).view(w.shape)
        return out.to(torch.bfloat16)


class LazyExperts(nn.Module):
    """Qwen4MoeTextExperts.forward with the routed experts dequantised on demand."""

    def __init__(self, sh, layer, cfg, prefix="model.language_model.layers"):
        super().__init__()
        self.sh, self.layer, self.prefix = sh, layer, prefix
        self.num_experts = cfg.num_experts
        self.act_fn = nn.functional.silu

    def weights(self, e):
        p = f"{self.prefix}.{self.layer}.mlp.experts.{e}"
        gate_up = torch.cat([self.sh.fp8_dequant(f"{p}.gate_proj.weight"), self.sh.fp8_dequant(f"{p}.up_proj.weight")], 0)
        return gate_up, self.sh.fp8_dequant(f"{p}.down_proj.weight")

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            gate_up_w, down_w = self.weights(int(expert_idx))
            gate_up_w, down_w = gate_up_w.to(hidden_states.dtype), down_w.to(hidden_states.dtype)
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = nn.functional.linear(current_state, gate_up_w).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = nn.functional.linear(current_hidden_states, down_w)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


class LazyNGramTable(nn.Module):
    """nn.Embedding(160_003_584, 128) over the 128 FP8 shards, read row by row."""

    def __init__(self, sh, layer, dtype, prefix="model.language_model.layers"):
        super().__init__()
        self.sh, self.dtype = sh, dtype
        self.names = [f"{prefix}.{layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(128)]
        self.rows = sh.where[self.names[0]][3][0]
        self.weight = torch.empty(0, dtype=dtype)  # device probe used by the reference forward

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = torch.empty(len(flat), 128, dtype=torch.bfloat16)
        shard, row = flat // self.rows, flat % self.rows
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            out[torch.from_numpy(sel)] = self.sh.fp8_dequant(self.names[s], rows=row[sel])
        return out.view(*ids.shape, 128).to(self.dtype)


def build(model_dir, dtype=torch.bfloat16, num_layers=None, lazy_experts=True):
    cfg = AutoConfig.from_pretrained(model_dir)
    tc = copy.deepcopy(cfg.text_config)
    tc._attn_implementation = "eager"
    tc._experts_implementation = "eager"  # the reference experts loop, not a grouped-matmul dispatch
    if num_layers is not None:
        tc.num_hidden_layers = num_layers
        tc.layer_types = tc.layer_types[:num_layers]
    sh = Shards(model_dir)
    with torch.device("meta"):
        model = M.Qwen4MoeForCausalLM._from_config(tc, torch_dtype=dtype)
    for i, layer in enumerate(model.model.layers):
        if lazy_experts:
            layer.mlp.experts = LazyExperts(sh, i, tc)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = LazyNGramTable(sh, i, dtype)
    model.to_empty(device="cpu")
    model.model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(config=tc)
    state, missing = {}, []
    for name, t in list(model.state_dict().items()):
        if "rotary_emb" in name:
            continue
        ck = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        if ck in sh.where:
            state[name] = sh.tensor(ck).to(t.dtype if t.is_floating_point() else t.dtype)
        elif name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
            L = int(name.split(".")[2])
            p = f"model.language_model.layers.{L}.mlp.experts"
            if name.endswith("gate_up_proj"):
                state[name] = torch.stack([torch.cat([sh.fp8_dequant(f"{p}.{e}.gate_proj.weight"),
                                                      sh.fp8_dequant(f"{p}.{e}.up_proj.weight")]) for e in range(tc.num_experts)]).to(dtype)
            else:
                state[name] = torch.stack([sh.fp8_dequant(f"{p}.{e}.down_proj.weight") for e in range(tc.num_experts)]).to(dtype)
        else:
            missing.append(name)
    if missing:
        raise SystemExit(f"weights not found in the checkpoint: {missing[:8]} (+{len(missing) - 8 if len(missing) > 8 else 0})")
    model.load_state_dict(state, strict=False, assign=True)
    model.eval()
    return model, tc, sh


@torch.no_grad()
def greedy(model, prompt_ids, n_new, topk=20):
    """Prefill + greedy decode with the cache; per step the top-k logits (fp32) of the next token."""
    cache = DynamicCache(config=model.config)
    ids = torch.tensor([prompt_ids])
    out = model(input_ids=ids, cache=cache, use_cache=True)
    steps, gen = [], []
    logits = out.logits[0, -1].float()
    for _ in range(n_new):
        v, i = torch.topk(logits, topk)
        steps.append({"ids": i.tolist(), "logits": v.tolist()})
        nxt = int(i[0])
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        logits = out.logits[0, -1].float()
    return gen, steps


def selfcheck(model_dir):
    """Lazy modules == the unmodified transformers model on a 4-layer truncation (PLE layer 1, first attention layer 3)."""
    torch.manual_seed(0)
    lazy, _, _ = build(model_dir, num_layers=4, lazy_experts=True)
    full, _, _ = build(model_dir, num_layers=4, lazy_experts=False)
    ids = torch.randint(0, 248000, (1, 96))
    a = lazy(input_ids=ids).logits
    b = full(input_ids=ids).logits
    same = torch.equal(a, b)
    print(json.dumps({"selfcheck": "lazy_experts_vs_reference_4layers(GDN,PLE,GDN,attn)", "bitwise_equal": same,
                      "max_abs_diff": float((a.float() - b.float()).abs().max())}))
    # n-gram rows: lazy gather vs direct dequantisation of whole shard slices.
    sh = Shards(model_dir)
    t = LazyNGramTable(sh, 1, torch.bfloat16)
    rows = torch.tensor([[0, 1, t.rows - 1, t.rows, 5 * t.rows + 7, 128 * t.rows - 1]])
    got = t(rows)[0]
    ref = torch.stack([sh.fp8_dequant(t.names[int(r) // t.rows], rows=[int(r) % t.rows])[0] for r in rows[0]])
    print(json.dumps({"selfcheck": "ngram_rows", "bitwise_equal": torch.equal(got, ref)}))
    return same


GOLDEN = [
    # name, messages, tools, prompt-length target in tokens (pad with filler), new tokens
    ("prose_short", [{"role": "user", "content": "Explain in two sentences why the sky is blue."}], None, 0, 32),
    ("code_short", [{"role": "user", "content": "Write a Python function that merges two sorted lists."}], None, 0, 32),
    ("cjk_short", [{"role": "user", "content": "用三句话介绍一下长江。"}], None, 0, 32),
    ("tool_short", [{"role": "user", "content": "What is the weather in Shanghai right now?"}],
     [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}], 0, 32),
    ("agent_multiturn", [{"role": "user", "content": "List the files in /tmp and count them."},
                         {"role": "assistant", "content": "", "reasoning_content": "I should run ls.",
                          "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls /tmp | wc -l\"}"}}]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "17"}],
     [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}], 0, 32),
]


# Enlarged set (plan 7): 16 more prompts x 48 steps for a statistically meaningful G-tok.
_W = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
_B = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["cmd"]}}},
      {"type": "function", "function": {"name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
GOLDEN2 = [
    ("g2_math", [{"role": "user", "content": "A train travels 180 km in 2.5 hours. What is its average speed in m/s? Show the steps."}], None, 0, 48),
    ("g2_logic", [{"role": "user", "content": "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly."}], None, 0, 48),
    ("g2_rust", [{"role": "user", "content": "Write a Rust function that returns the n-th Fibonacci number using iteration, with a doc comment."}], None, 0, 48),
    ("g2_sql", [{"role": "user", "content": "Write an SQL query that returns the top 3 customers by total order amount from tables customers(id, name) and orders(id, customer_id, amount)."}], None, 0, 48),
    ("g2_zh_essay", [{"role": "user", "content": "请用一段话解释什么是机器学习中的过拟合，并给出一个避免过拟合的方法。"}], None, 0, 48),
    ("g2_zh_poem", [{"role": "user", "content": "写一首关于秋天的五言绝句。"}], None, 0, 48),
    ("g2_ja", [{"role": "user", "content": "富士山について三文で説明してください。"}], None, 0, 48),
    ("g2_ko", [{"role": "user", "content": "서울의 유명한 관광지 세 곳을 알려주세요."}], None, 0, 48),
    ("g2_summary", [{"role": "system", "content": "You are a concise assistant. Answer in at most three bullet points."},
                    {"role": "user", "content": "Summarise the benefits and drawbacks of remote work for software teams."}], None, 0, 48),
    ("g2_json", [{"role": "user", "content": "Return a JSON object with keys name, age and hobbies for a fictional person. Output only JSON."}], None, 0, 48),
    ("g2_tool_weather2", [{"role": "user", "content": "Is it colder in Beijing or in Oslo today? Use Fahrenheit."}], _W, 0, 48),
    ("g2_tool_bash", [{"role": "user", "content": "How many Python files are in the current directory tree? Use the tools."}], _B, 0, 48),
    ("g2_tool_result", [{"role": "user", "content": "Read config.yaml and tell me the port."},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"config.yaml\"}"}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "server:\n  host: 0.0.0.0\n  port: 8443\nlog_level: info"}], _B, 0, 48),
    ("g2_multiturn", [{"role": "user", "content": "My name is Lin and I like hiking."}, {"role": "assistant", "content": "Nice to meet you, Lin! Hiking is a great hobby."},
                      {"role": "user", "content": "Suggest a weekend plan for me based on what you know."}], None, 0, 48),
    ("g2_effort_off", [{"role": "user", "content": "What is the capital of Australia?"}], None, 0, 48),
    ("g2_long_sys", [{"role": "system", "content": " ".join(["Follow the style guide: use short sentences, active voice, no jargon, and cite assumptions."] * 40)},
                     {"role": "user", "content": "Explain how a hash map works."}], None, 0, 48),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selfcheck", "golden", "judge"])
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--only")
    ap.add_argument("--set", default="small", choices=["small", "big"])
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    if a.cmd == "selfcheck":
        sys.exit(0 if selfcheck(a.model_dir) else 1)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    if a.cmd == "judge":
        # f32 judge: teacher-force prompt + golden tokens in one forward pass, top-5 per generated step.
        model, _, _ = build(a.model_dir, dtype=torch.float32)
        for path in sorted(os.listdir(a.out_dir)):
            if not path.endswith(".bf16.json") or (a.only and not path.startswith(a.only + ".")):
                continue
            rec = json.load(open(os.path.join(a.out_dir, path)))
            ids = rec["prompt_ids"] + rec["gen_ids"][:-1]
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids])).logits[0].float()
            n0 = len(rec["prompt_ids"]) - 1
            steps = []
            for i in range(len(rec["gen_ids"])):
                v, j = torch.topk(logits[n0 + i], 5)
                steps.append({"ids": j.tolist(), "logits": v.tolist()})
            rec32 = dict(rec, dtype="fp32_judge", steps=steps)
            with open(os.path.join(a.out_dir, path.replace(".bf16.json", ".fp32.json")), "w") as f:
                json.dump(rec32, f, ensure_ascii=False)
            print(json.dumps({"judged": rec["name"]}), flush=True)
        return
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(a.model_dir, "encoding_qwen4.py"))
    enc = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = enc
    spec.loader.exec_module(enc)
    encoder = enc.Qwen4ChatEncoder(tok)
    t0 = time.time()
    model, _, _ = build(a.model_dir, dtype=dtype)
    print(f"model built in {time.time() - t0:.1f} s", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, msgs, tools, _target, n_new in (GOLDEN if a.set == "small" else GOLDEN2):
        if a.only and a.only != name:
            continue
        segs = encoder.encode(msgs, tools, add_generation_prompt=True, **({"reasoning_effort": "off"} if name == "g2_effort_off" else {}))
        prompt = encoder.to_tokens(segs)
        t0 = time.time()
        gen, steps = greedy(model, prompt, n_new)
        rec = {"name": name, "dtype": a.dtype, "messages": msgs, "tools": tools, "prompt_ids": prompt,
               "gen_ids": gen, "steps": steps, "text": tok.decode(gen), "seconds": time.time() - t0}
        with open(os.path.join(a.out_dir, f"{name}.{a.dtype}.json"), "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        print(json.dumps({"golden": name, "prompt_tokens": len(prompt), "gen": len(gen), "seconds": round(rec["seconds"], 1),
                          "text": rec["text"][:160]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
