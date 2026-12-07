"""P5 server checks, part 2: tool_choice (none / required / named), parallel_tool_calls=false, logprobs, logit_bias,
penalties, /v1/completions (stream == non-stream), 429 when the queue is full (start the server with
Q4_MAX_QUEUE=2)."""
import concurrent.futures as cf
import math
import time
import sys

import openai

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
c = openai.OpenAI(base_url=url, api_key="x", timeout=1800, max_retries=0)
M = "qwen4-35b-a3b"
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


def chat(msgs, **kw):
    kw.setdefault("temperature", 0)
    return c.chat.completions.create(model=M, messages=msgs, **kw)


fn = lambda n, d, props: {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": props, "required": list(props)}}}
tools = [fn("get_weather", "Current weather of a city", {"city": {"type": "string"}}),
         fn("get_time", "Current local time of a city", {"city": {"type": "string"}})]
q = [{"role": "user", "content": "What's the weather in Paris? Use the tool."}]

r = chat(q, tools=tools, tool_choice="none", max_tokens=300, reasoning_effort="none")
check("tool_choice none", not r.choices[0].message.tool_calls and r.choices[0].finish_reason in ("stop", "length"), repr((r.choices[0].message.content or "")[:80]))

r = chat([{"role": "user", "content": "Say hi to me."}], tools=tools, tool_choice="required", max_tokens=300, reasoning_effort="none")
tc = r.choices[0].message.tool_calls or []
check("tool_choice required (no thinking)", tc and r.choices[0].finish_reason == "tool_calls", tc[0].function.name + " " + tc[0].function.arguments if tc else repr(r.choices[0].message.content))

r = chat([{"role": "user", "content": "Say hi to me."}], tools=tools, tool_choice="required", max_tokens=2000, reasoning_effort="low")
tc = r.choices[0].message.tool_calls or []
check("tool_choice required (after reasoning)", tc and r.choices[0].finish_reason == "tool_calls", tc[0].function.name if tc else repr(r.choices[0].message.content))

r = chat(q, tools=tools, tool_choice={"type": "function", "function": {"name": "get_time"}}, max_tokens=300, reasoning_effort="none")
tc = r.choices[0].message.tool_calls or []
check("tool_choice named", tc and all(t.function.name == "get_time" for t in tc), str([(t.function.name, t.function.arguments) for t in tc]))

q2 = [{"role": "user", "content": "What's the weather in Paris, in Tokyo and in Lima? Call the tool for each city."}]
r = chat(q2, tools=tools, max_tokens=600, reasoning_effort="none")
n_par = len(r.choices[0].message.tool_calls or [])
r = chat(q2, tools=tools, parallel_tool_calls=False, max_tokens=600, reasoning_effort="none")
n_one = len(r.choices[0].message.tool_calls or [])
check("parallel_tool_calls false", n_one == 1, f"default {n_par} calls, false {n_one}")

r = chat([{"role": "user", "content": "What is 2+2? Answer with the number only."}], max_tokens=20, reasoning_effort="none", logprobs=True, top_logprobs=3)
lp = r.choices[0].logprobs.content if r.choices[0].logprobs else []
good = lp and all(abs(e.logprob - e.top_logprobs[0].logprob) < 1e-4 and e.token == e.top_logprobs[0].token for e in lp)
check("logprobs (greedy = top-1)", good and "".join(e.token for e in lp).startswith(r.choices[0].message.content or "?"),
      str([(e.token, round(e.logprob, 3)) for e in lp[:4]]))
check("logprobs sum to <= 1", lp and all(sum(math.exp(t.logprob) for t in e.top_logprobs) <= 1.0001 for e in lp))

base = chat([{"role": "user", "content": "Name a colour. One word."}], max_tokens=10, reasoning_effort="none").choices[0].message.content
import json as _json, urllib.request as _u
_req = _u.Request(url.rsplit("/v1", 1)[0] + "/tokenize", data=_json.dumps({"prompt": base}).encode(), headers={"Content-Type": "application/json"})
first = _json.load(_u.urlopen(_req))["tokens"][0]
r = chat([{"role": "user", "content": "Name a colour. One word."}], max_tokens=10, reasoning_effort="none", logit_bias={str(first): -100})
check("logit_bias -100 removes the first token", r.choices[0].message.content != base, f"{base!r} -> {r.choices[0].message.content!r}")

r = chat([{"role": "user", "content": "Write the word 'go' twenty times."}], max_tokens=60, reasoning_effort="none", frequency_penalty=1.5, presence_penalty=0.5)
check("penalties accepted", r.choices[0].message.content is not None, repr(r.choices[0].message.content[:60]))

# /v1/completions
cr = c.completions.create(model=M, prompt="The capital of France is", max_tokens=8, temperature=0)
txt = cr.choices[0].text
st = "".join(ch.choices[0].text for ch in c.completions.create(model=M, prompt="The capital of France is", max_tokens=8, temperature=0, stream=True) if ch.choices)
check("completions", "Paris" in txt and st == txt, f"{txt!r} / stream {st!r}")
cr = c.completions.create(model=M, prompt="1, 2, 3, 4,", max_tokens=30, temperature=0, stop=["8"])
check("completions stop", "8" not in cr.choices[0].text and cr.choices[0].finish_reason == "stop", repr(cr.choices[0].text))
try:
    c.completions.create(model=M, prompt="x", echo=True, max_tokens=2)
    check("completions echo rejected", False)
except openai.BadRequestError:
    check("completions echo rejected", True)

# 429: three concurrent long requests with Q4_MAX_QUEUE=2


def long_req(i):
    time.sleep(0.3 * i)  # after the previous job has finished (a running job counts toward the queue)
    try:
        s = c.chat.completions.create(model=M, messages=[{"role": "user", "content": f"Count to {200 + i}."}], temperature=0, max_tokens=300, reasoning_effort="none", stream=True)
        for _ in s:
            pass
        return 200
    except openai.RateLimitError:
        return 429


time.sleep(5)
with cf.ThreadPoolExecutor(3) as ex:
    codes = list(ex.map(long_req, range(3)))
check("429 when the queue is full", sorted(codes) == [200, 200, 429], str(codes))
print("ALL PASS" if ok else "SOME FAILED")
