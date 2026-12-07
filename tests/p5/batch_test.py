"""Continuous batching check: N concurrent streaming chat requests (mixed greedy / sampling, one with tools);
prints per-request TTFT, tokens, rate, and the aggregate rate. Usage: batch_test.py [base_url] [n] [max_tokens]"""
import sys
import threading
import time

from openai import OpenAI

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MAXT = int(sys.argv[3]) if len(sys.argv) > 3 else 200
PROMPTS = [
    "Write a Rust function that returns the n-th Fibonacci number iteratively, with a doc comment.",
    "Write a haiku about the moon.",
    "用中文写一篇关于秋天的短文，大约三百字。",
    "Explain in detail how a hash map handles collisions, and compare open addressing with separate chaining.",
    "Write a Python script that downloads a web page and counts word frequencies.",
    "What are the main differences between TCP and UDP? Give examples.",
    "Translate to French: The weather is lovely today and we are going to the park.",
    "List five tips for writing clean code, with a short explanation each.",
]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
cl = OpenAI(base_url=BASE, api_key="x", timeout=600)
res = [None] * N


def one(i):
    t0 = time.time()
    first = None
    n = 0
    text = ""
    calls = 0
    kw = dict(model="x", max_tokens=MAXT, stream=True, stream_options={"include_usage": True})
    if i % 3 == 1:
        kw["temperature"] = 0.7
        kw["seed"] = 7
    else:
        kw["temperature"] = 0
    msgs = [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]
    if i == N - 1 and N > 2:
        msgs = [{"role": "user", "content": "What's the weather in Paris?"}]
        kw["tools"] = TOOLS
    usage = None
    for ch in cl.chat.completions.create(messages=msgs, **kw):
        if ch.usage:
            usage = ch.usage
        if not ch.choices:
            continue
        d = ch.choices[0].delta
        piece = (d.content or "") + (getattr(d, "reasoning_content", None) or "")
        if d.tool_calls:
            calls += 1
        if (piece or d.tool_calls) and first is None:
            first = time.time() - t0
        text += d.content or ""
    el = time.time() - t0
    n = usage.completion_tokens if usage else 0
    res[i] = (first or el, n, el, calls, text)


t0 = time.time()
th = [threading.Thread(target=one, args=(i,)) for i in range(N)]
for t in th:
    t.start()
for t in th:
    t.join()
wall = time.time() - t0
tot = 0
for i, r in enumerate(res):
    ttft, n, el, calls, text = r
    tot += n
    gen = max(el - ttft, 1e-6)
    print(f"req {i}: ttft {ttft:.2f} s, {n} tokens, {n / gen:.1f} tok/s, calls {calls}: {text[:70]!r}")
print(f"ALL {N} requests: {tot} tokens in {wall:.1f} s = {tot / wall:.1f} tok/s aggregate")
