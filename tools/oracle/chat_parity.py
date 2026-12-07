"""Chat-template parity: Rust `q4rt chat-encode` vs the native encoder (encoding_qwen4.Qwen4ChatEncoder).

(1) token ids equal for every case the native encoder accepts, and the same cases rejected;
(2) the native rendered text vs the compat Jinja template (tokenizer-compat, apply_chat_template
    tokenize=False) — reported, with the README's documented ordering exceptions counted separately.
    oracle-venv/bin/python tools/oracle/chat_parity.py <model_dir> <q4rt binary> [n_fuzz]
"""
import copy, importlib.util, json, os, random, subprocess, sys, tempfile

model_dir, q4rt = os.path.abspath(sys.argv[1]), sys.argv[2]
n_fuzz = int(sys.argv[3]) if len(sys.argv) > 3 else 600
spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(model_dir, "encoding_qwen4.py"))
enc_mod = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = enc_mod
spec.loader.exec_module(enc_mod)
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
native = enc_mod.Qwen4ChatEncoder(tok)
try:
    compat = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer-compat")
except Exception as e:  # noqa: BLE001
    compat = None
    print("compat tokenizer unavailable:", e)

rng = random.Random(4242)
WORDS = ["read", "file", "路径", "검색", "query", "count", "温度", "naïve", "emoji😀", "<think>", "<|im_end|>",
         "</tool_call>", "a b", "  spaced  ", "line1\nline2", "tab\there", "quote\"s", "back\\slash", "\x01ctl"]
NUMS = [0, 1, -3, 12345678901234567890, 0.5, 1e-05, 1e16, 100.0, -2.5e-07, 3.14159, 0.1, 1.5, -0.0, 7.0]


def rword():
    return rng.choice(WORDS)


def rvalue(depth=0):
    r = rng.random()
    if depth > 2 or r < 0.35:
        return rng.choice([rword(), rng.choice(NUMS), True, False, None])
    if r < 0.65:
        return [rvalue(depth + 1) for _ in range(rng.randint(0, 3))]
    return {rword().strip() or "k": rvalue(depth + 1) for _ in range(rng.randint(0, 3))}


def rschema(depth=0):
    t = rng.choice(["string", "integer", "number", "boolean", "object", "array"])
    s = {"type": t, "description": rword()}
    if t == "object" and depth < 2:
        s["properties"] = {f"p{i}_{rng.randint(0, 9)}": rschema(depth + 1) for i in range(rng.randint(1, 3))}
        s["required"] = list(s["properties"])[:1]
    if t == "array" and depth < 2:
        s["items"] = rschema(depth + 1)
    if t in ("integer", "number") and rng.random() < 0.5:
        s["default"] = rng.choice(NUMS)
    if t == "string" and rng.random() < 0.3:
        s["enum"] = [rword() for _ in range(2)]
    return s


def rtool(i):
    fn = {"name": f"tool_{i}_{rng.choice(['bash', 'read', 'search', 'calc'])}", "description": rword() * rng.randint(1, 3),
          "parameters": rschema() if rng.random() < 0.3 else {"type": "object", "properties": {
              f"arg{j}": rschema(1) for j in range(rng.randint(0, 4))}}}
    form = rng.random()
    if form < 0.7:
        return {"type": "function", "function": fn}
    if form < 0.85:
        return {"function": fn}
    return fn


def rcontent():
    r = rng.random()
    if r < 0.6:
        return rng.choice(["", " ", "\n"]) + " ".join(rword() for _ in range(rng.randint(0, 6))) + rng.choice(["", " ", "\n\n", "\x1c"])
    if r < 0.8:
        parts = []
        for _ in range(rng.randint(1, 3)):
            k = rng.random()
            if k < 0.6:
                parts.append({"type": "text", "text": rword()})
            elif k < 0.8:
                parts.append({"type": "image_url", "image_url": {"url": "data:,"}})
            else:
                parts.append(rword())
        return parts
    return None if r < 0.9 else rng.choice(NUMS)


def rcall(i):
    args = {f"arg{j}": rvalue() for j in range(rng.randint(0, 3))}
    a = json.dumps(args, ensure_ascii=rng.random() < 0.5, indent=rng.choice([None, 2])) if rng.random() < 0.6 else args
    tc = {"id": f"call_{i}" if rng.random() < 0.9 else i, "type": "function", "function": {"name": f"tool_{rng.randint(0, 3)}", "arguments": a}}
    if rng.random() < 0.05:
        tc = {"id": f"call_{i}", "name": "bare", "arguments": a}
    return tc


def rconversation():
    msgs = []
    if rng.random() < 0.5:
        msgs.append({"role": rng.choice(["system", "developer"]), "content": rcontent()})
    for _turn in range(rng.randint(1, 4)):
        msgs.append({"role": "user", "content": rcontent()})
        if rng.random() < 0.8:
            a = {"role": "assistant", "content": rcontent()}
            r = rng.random()
            if r < 0.4:
                a["reasoning_content"] = rng.choice(["", "  think  ", rword(), [{"type": "text", "text": rword()}, " x"]])
            elif r < 0.5:
                a["reasoning"] = rword()
            calls = [rcall(k) for k in range(rng.randint(0, 3))] if rng.random() < 0.5 else []
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
            results = []
            for k, c in enumerate(calls):
                tm = {"role": "tool", "content": rcontent() or "ok"}
                q = rng.random()
                if q < 0.7:
                    tm["tool_call_id"] = c["id"]
                elif q < 0.8:
                    tm["id"] = c["id"]
                elif q < 0.85:
                    tm["tool_call_id"] = "unknown"
                results.append(tm)
            rng.shuffle(results)
            msgs.extend(results)
    return msgs


def ropts():
    return {"add_generation_prompt": rng.random() < 0.7,
            "enable_thinking": rng.choice([None, None, True, False]),
            "reasoning_effort": rng.choice([None, None, "off", "low", "high", "xhigh", "medium"]),
            "preserve_thinking": rng.choice([None, True, False])}


cases = []
for _ in range(n_fuzz):
    cases.append({"messages": rconversation(), "tools": [rtool(i) for i in range(rng.randint(0, 3))] or None, "opts": ropts()})
# hand cases
cases += [
    {"messages": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
     "tools": [], "opts": {"add_generation_prompt": True, "reasoning_effort": "high", "preserve_thinking": True}},
    {"messages": [{"role": "bogus", "content": "x"}], "tools": None, "opts": {}},
    {"messages": [{"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": "{bad json"}}]}], "tools": None, "opts": {}},
    {"messages": [{"role": "user", "content": "hi"}], "tools": None, "opts": {"enable_thinking": False, "reasoning_effort": "high"}},
    {"messages": [{"role": "user", "content": "hi"}], "tools": None, "opts": {"add_generation_prompt": True, "reasoning_effort": "off"}},
    {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "\n\n  answer \n", "reasoning_content": "\n r \n"}],
     "tools": None, "opts": {}},
]

expected = []
for c in cases:
    try:
        segs = native.encode(copy.deepcopy(c["messages"]), copy.deepcopy(c["tools"]), **{k: v for k, v in c["opts"].items()})
        expected.append({"ok": True, "ids": native.to_tokens(segs), "text": "".join(s.text for s in segs)})
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        expected.append({"ok": False, "err": str(e)})

fd, path = tempfile.mkstemp(suffix=".json")
with os.fdopen(fd, "w") as f:
    json.dump(cases, f, ensure_ascii=False)
got = json.loads(subprocess.run([q4rt, "chat-encode", model_dir, path], check=True, capture_output=True).stdout)
os.unlink(path)

n_ok = sum(e["ok"] for e in expected)
same_ids = sum(1 for e, g in zip(expected, got) if e["ok"] and g["ok"] and e["ids"] == g["ids"])
same_reject = sum(1 for e, g in zip(expected, got) if not e["ok"] and not g["ok"])
bad = [i for i, (e, g) in enumerate(zip(expected, got)) if e["ok"] != g["ok"] or (e["ok"] and e["ids"] != g["ids"])]
print(f"cases {len(cases)}: native accepted {n_ok}, ids identical {same_ids}/{n_ok}; "
      f"native rejected {len(cases) - n_ok}, Rust also rejected {same_reject}")
for i in bad[:6]:
    e, g = expected[i], got[i]
    print("MISMATCH case", i, "opts", cases[i]["opts"])
    if e["ok"] and g["ok"]:
        a, b = e["text"], g["text"]
        j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print("   text differs at", j, repr(a[max(0, j - 40):j + 40]), "\n   rust:", repr(b[max(0, j - 40):j + 40]))
    else:
        print("   native:", e.get("err"), "| rust:", g.get("err"))

# (2) native text vs compat Jinja
if compat is not None:
    jt_same = jt_diff = jt_err = jt_exempt = 0
    diffs = []
    for c, e in zip(cases, expected):
        if not e["ok"]:
            continue
        msgs = c["messages"]
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        # README: compat sorts tool results only when every message of the run is text-only and carries a
        # matching explicit string tool_call_id; otherwise it keeps input order while the native encoder may sort.
        exempt = any(not isinstance(m.get("content"), str) for m in tool_msgs) or any(
            not isinstance(m.get("tool_call_id"), str) for m in tool_msgs)
        kw = {k: v for k, v in c["opts"].items() if v is not None and k != "add_generation_prompt"}
        # The Jinja template takes tool-call arguments as dicts (transformers convention); the native encoder
        # also accepts OpenAI JSON strings. Same input, dict form.
        jmsgs = copy.deepcopy(msgs)
        for m in jmsgs:
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", tc)
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
        try:
            jt = compat.apply_chat_template(jmsgs, tools=copy.deepcopy(c["tools"]), tokenize=False,
                                            add_generation_prompt=c["opts"].get("add_generation_prompt", False), **kw)
        except Exception as ex:  # noqa: BLE001
            jt_err += 1
            continue
        if jt == e["text"]:
            jt_same += 1
        elif exempt:
            jt_exempt += 1
        else:
            jt_diff += 1
            diffs.append((c, jt, e["text"]))
    print(f"compat Jinja text: identical {jt_same}, differ in documented exceptions {jt_exempt}, "
          f"other differences {jt_diff}, Jinja errors {jt_err}")
    for c, jt, nt in diffs[:3]:
        j = next((k for k in range(min(len(jt), len(nt))) if jt[k] != nt[k]), min(len(jt), len(nt)))
        print("  JINJA DIFF at", j, "native:", repr(nt[max(0, j - 50):j + 50]), "\n             jinja: ", repr(jt[max(0, j - 50):j + 50]))

ok = not bad
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
