"""Tokenizer parity: Rust `q4rt tok-encode` vs the official Qwen4Tokenizer (tokenization_qwen4.py).

Builds a corpus of >= 10k texts (code, docs, CJK, emoji, combining marks, CRLF, whitespace runs, digits,
special-token look-alikes, every special token), encodes it with both, in data mode (allow_special=False)
and protocol mode (allow_special=True), and compares ids exactly; also compares the Rust streamed
detokenization with Python's decode. Run with the oracle venv:
    oracle-venv/bin/python tools/oracle/tok_parity.py <model_dir> <q4rt binary>
"""
import glob, json, os, random, subprocess, sys, tempfile

model_dir, q4rt = sys.argv[1], sys.argv[2]
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(os.path.abspath(model_dir), trust_remote_code=True)
assert type(tok).__name__ == "Qwen4Tokenizer", type(tok)

rng = random.Random(1234)
texts = []
# 1. Real text and code: every line (and some multi-line blocks) of local sources.
srcs = glob.glob(os.path.join(model_dir, "*.py")) + glob.glob(os.path.join(model_dir, "*.md"))
here = os.path.dirname(os.path.abspath(__file__))
srcs += glob.glob(os.path.join(here, "../../crates/**/*.rs"), recursive=True)
srcs += glob.glob(os.path.join(here, "../../kernels/**/*.cl"), recursive=True)
for p in sorted(srcs):
    lines = open(p, encoding="utf-8", errors="replace").read().split("\n")
    texts += [l for l in lines if l]
    for i in range(0, len(lines), 7):
        texts.append("\n".join(lines[i:i + 7]))
        texts.append("\r\n".join(lines[i:i + 3]))
# 2. Synthetic: scripts, emoji, combining marks, whitespace, digits, contractions, special look-alikes.
pieces = ["中文分词测试，", "日本語のテキスト。", "한국어 문장입니다.", "Ünïcödé café naïve", "é̂ä",
          "😀👍🏽🇨🇳👨‍👩‍👧", "\t\t  ", "   \n\n  ", "\r\n", "1234567890", "3.14159e-10", "I'm you're we've they'll",
          "<think>", "</think>", "<tool_call>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<function=bash>",
          "<parameter=cmd>", "</parameter>", "{\"a\": [1, 2.5, null]}", "def f(x):\n    return x**2\n", "  ", " ",
          "​", "ـــ", "مرحبا بالعالم", "Привет, мир!", "Ελληνικά", "हिन्दी पाठ", "ไทย", "\x00\x01", "﻿"]
specials = list(tok.special_tokens.keys())
for _ in range(9000):
    n = rng.randint(1, 8)
    texts.append("".join(rng.choice(pieces + specials[:40]) for _ in range(n)))
texts += specials
texts = [t for t in texts if t is not None]
print(f"corpus: {len(texts)} texts", flush=True)

fd, corpus = tempfile.mkstemp(suffix=".json")
with os.fdopen(fd, "w") as f:
    json.dump(texts, f, ensure_ascii=False)
ok = True
for allow in (False, True):
    expect = [tok.tokenize_segment(t, allow_special=allow) for t in texts]
    cmd = [q4rt, "tok-encode", model_dir, corpus] + (["--allow-special"] if allow else [])
    got = json.loads(subprocess.run(cmd, check=True, capture_output=True).stdout)
    bad = [i for i in range(len(texts)) if expect[i] != got["ids"][i]]
    dbad = [i for i in range(len(texts)) if tok.decode(expect[i]) != got["streamed"][i]]
    print(f"allow_special={allow}: {len(texts) - len(bad)}/{len(texts)} id-exact, "
          f"{len(texts) - len(dbad)}/{len(texts)} detok-exact")
    for i in bad[:5]:
        print("  MISMATCH", repr(texts[i][:80]), expect[i][:12], got["ids"][i][:12])
    for i in dbad[:5]:
        print("  DETOK", repr(tok.decode(expect[i])[:60]), repr(got["streamed"][i][:60]))
    ok &= not bad and not dbad
os.unlink(corpus)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
