"""Response-parser parity: Rust `q4rt parse-response` vs the official code.

Expected result = block structure of encoding_qwen4.parse_assistant_response_ids (control-token boundaries,
<|im_end|> cut, errors) with each call decoded by qwen4_detector._decode_call (schema-typed arguments,
json.dumps(ensure_ascii=False)). qwen4_detector imports sglang; its pure functions are loaded without it.
    oracle-venv/bin/python tools/oracle/parse_parity.py <model_dir> <q4rt binary> [n]
"""
import importlib.util, json, os, random, re, subprocess, sys, tempfile

model_dir, q4rt = os.path.abspath(sys.argv[1]), sys.argv[2]
n_cases = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(model_dir, "encoding_qwen4.py"))
enc = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = enc
spec.loader.exec_module(enc)
det_src = open(os.path.join(model_dir, "qwen4_detector.py"), encoding="utf-8").read()
det_src = re.sub(r"^from sglang.*$", "", det_src, flags=re.M).split("class Qwen4Detector")[0]
det = {}
exec(compile(det_src, "qwen4_detector.py", "exec"), det)
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
T = {t: tok.tokenize_segment(t, allow_special=True)[0] for t in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")}
rng = random.Random(99)

TOOLS = [
    {"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {
        "a": {"type": "integer"}, "b": {"type": "number"}, "op": {"type": "string", "enum": ["add", "mul"]},
        "flag": {"type": "boolean"}, "cfg": {"type": "object"}, "xs": {"type": "array"}, "z": {"type": "null"},
        "u": {"anyOf": [{"type": "null"}, {"type": "integer"}]}, "t": {"type": ["null", "number"]},
        "e": {"enum": [1, 2, 3]}, "ef": {"enum": [1, 2.5]}, "eb": {"enum": [True, False]}, "en": {"enum": [None]},
        "p": {"properties": {}}, "it": {"items": {}}, "zip": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "read file", "parameters": {"properties": {"path": {"type": "STRING"}}}}},
]
KEYS = ["a", "b", "op", "flag", "cfg", "xs", "z", "u", "t", "e", "ef", "eb", "en", "p", "it", "zip", "cmd", "timeout", "path", "free"]
VALUES = ["5", "5.0", "-0", "1e3", "2.5", "true", "false", "null", "[1, 2]", "{\"k\": [1.0, 1e-05]}", "\"quoted\"", "75001",
          "add", "ls -la\nwc -l", "not json {", "", " 7 ", "1e400", "12345678901234567890", "3.0e2", "[]", "{}",
          "line1\r\nline2", "中文", "<think>", "x</parameter>y"]


def data(text):
    return tok.tokenize_segment(text, allow_special=False)


def body_ids():
    name = rng.choice(["calc", "bash", "read file", " calc ", "", "unknown", "ba\nsh"])
    nl = rng.choice(["\n", "\n", "\r\n"])
    parts = [f"{nl}<function={name}>{nl}"]
    for _ in range(rng.randint(0, 4)):
        parts.append(f"<parameter={rng.choice(KEYS)}>{nl}{rng.choice(VALUES)}{nl}</parameter>{nl}")
    tail = rng.random()
    parts.append("</function>" + nl if tail < 0.92 else ("</function>" if tail < 0.96 else ""))
    return data("".join(parts))


def case():
    ids = []
    r = rng.random()
    if r < 0.85:
        ids.append(T["<think>"])
        ids += data(rng.choice(["", "let me think", " a <tool_call> b ", "多行\n推理"]))
        if rng.random() < 0.97:
            ids.append(T["</think>"])
    ids += data(rng.choice(["", "Answer.", "\n\nSure: ", "x</think>y"]))
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
        ids.append(T["<tool_call>"])
        ids += body_ids()
        if rng.random() < 0.97:
            ids.append(T["</tool_call>"])
        if rng.random() < 0.2:
            ids += data(rng.choice([" between ", "\n"]))
    if rng.random() < 0.7:
        ids.append(T["<|im_end|>"])
        if rng.random() < 0.2:
            ids += data("after end") + [T["<tool_call>"]]
    return ids


def expected(ids, tools):
    try:
        official = enc.parse_assistant_response_ids(ids, tok)
    except ValueError as e:
        return {"ok": False, "err": str(e)}
    # Same loop as the official parser, with the detector's call decoding.
    body = ids[: ids.index(T["<|im_end|>"])] if T["<|im_end|>"] in ids else list(ids)
    start = body.index(T["</think>"]) + 1 if body and body[0] == T["<think>"] else 0
    pos = next((i for i in range(start, len(body)) if body[i] == T["<tool_call>"]), len(body))
    calls = []
    while pos < len(body):
        close = body.index(T["</tool_call>"], pos + 1)
        m = enc._TOOLCALL_RE.fullmatch("<tool_call>" + tok.decode(body[pos + 1:close]) + "</tool_call>")
        c = det["_decode_call"](m.group("name"), m.group("body"), tools)
        if c is not None:
            calls.append({"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)})
        pos = next((i for i in range(close + 1, len(body)) if body[i] == T["<tool_call>"]), len(body))
    return {"ok": True, "reasoning": official["reasoning_content"], "content": official["content"], "calls": calls}


cases = [{"ids": case(), "tools": TOOLS if rng.random() < 0.85 else []} for _ in range(n_cases)]
exp = [expected(c["ids"], c["tools"]) for c in cases]
fd, path = tempfile.mkstemp(suffix=".json")
with os.fdopen(fd, "w") as f:
    json.dump(cases, f)
got = json.loads(subprocess.run([q4rt, "parse-response", model_dir, path], check=True, capture_output=True).stdout)
os.unlink(path)

def norm(r):
    return r if not r["ok"] else {k: r[k] for k in ("ok", "reasoning", "content", "calls")}

ok_n = sum(e["ok"] for e in exp)
same = sum(1 for e, g in zip(exp, got) if e["ok"] and g["ok"] and norm(e) == norm(g))
rej = sum(1 for e, g in zip(exp, got) if not e["ok"] and not g["ok"])
ncalls = sum(len(e["calls"]) for e in exp if e["ok"])
print(f"cases {len(cases)}: parsed {ok_n} ({ncalls} tool calls), identical {same}/{ok_n}; errors {len(cases) - ok_n}, Rust also errors {rej}")
bad = [i for i, (e, g) in enumerate(zip(exp, got)) if e["ok"] != g["ok"] or (e["ok"] and norm(e) != norm(g))]
for i in bad[:5]:
    print("MISMATCH", i, json.dumps(exp[i], ensure_ascii=False)[:300], "\n   rust:", json.dumps(got[i], ensure_ascii=False)[:300])
print("PASS" if not bad else "FAIL")
sys.exit(0 if not bad else 1)
