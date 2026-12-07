"""P5 server checks: prefix cache (cached_tokens, same output as uncached), stop strings, streaming == non-streaming,
client disconnect, tool calls (non-stream / stream, multi-turn with tool results)."""
import json
import sys
import time

import openai

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
c = openai.OpenAI(base_url=url, api_key="x", timeout=1800)
M = "qwen4-35b-a3b"
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


def chat(msgs, **kw):
    t = time.time()
    r = c.chat.completions.create(model=M, messages=msgs, temperature=0, **kw)
    return r, time.time() - t


# 1. prefix cache over a multi-turn conversation; the cached turn must equal the same request after a cache miss
sysmsg = {"role": "system", "content": "You are a concise assistant. " + "Background: " + " ".join(["The lighthouse stands on the northern cliff."] * 120)}
m1 = [sysmsg, {"role": "user", "content": "Where does the lighthouse stand? One sentence."}]
r1, t1 = chat(m1, max_tokens=200, reasoning_effort="low")
a1 = r1.choices[0].message
print("turn1", round(t1, 2), "s", r1.usage.prompt_tokens, "prompt tokens, cached", r1.usage.prompt_tokens_details.cached_tokens)
m2 = m1 + [{"role": "assistant", "content": a1.content, "reasoning_content": getattr(a1, "reasoning_content", None)},
           {"role": "user", "content": "And what colour could it be? One sentence."}]
r2, t2 = chat(m2, max_tokens=200, reasoning_effort="low")
cached2 = r2.usage.prompt_tokens_details.cached_tokens
check("turn2 uses the prefix cache", cached2 > 0, f"cached {cached2}/{r2.usage.prompt_tokens}, {t2:.2f} s (turn1 {t1:.2f} s)")
# cache miss: a different first request in between, then the same turn-2 request
chat([{"role": "user", "content": "Say hi."}], max_tokens=20, reasoning_effort="low")
r2b, t2b = chat(m2, max_tokens=200, reasoning_effort="low")
# bitwise only when the reused state is prompt-only (server with Q4_CKPT_END=0): the end-of-reply checkpoint holds
# the reply as computed by decode / verify, an uncached run prefills it (DPAS), equivalent but not bitwise
strict = len(sys.argv) > 2 and sys.argv[2] == "strict"
(check if strict else lambda n, c, i="": print("INFO", n, bool(c), i))("turn2 uncached == cached output", r2b.choices[0].message.content == r2.choices[0].message.content and
      getattr(r2b.choices[0].message, "reasoning_content", None) == getattr(r2.choices[0].message, "reasoning_content", None),
      f"uncached cached_tokens {r2b.usage.prompt_tokens_details.cached_tokens}, {t2b:.2f} s")

# 2. stop strings
r, _ = chat([{"role": "user", "content": "Count from 1 to 20 separated by commas, nothing else."}], max_tokens=400, reasoning_effort="none", stop=["7"])
txt = r.choices[0].message.content or ""
check("stop string", "7" not in txt and r.choices[0].finish_reason == "stop", repr(txt[-40:]))

# 3. streaming == non-streaming (content and reasoning)
msgs = [{"role": "user", "content": "Name three prime numbers. Short answer."}]
r, _ = chat(msgs, max_tokens=2000, reasoning_effort="low")
s = c.chat.completions.create(model=M, messages=msgs, temperature=0, max_tokens=2000, reasoning_effort="low", stream=True,
                              stream_options={"include_usage": True})
content, reasoning, finish, usage = "", "", None, None
for ch in s:
    if ch.usage:
        usage = ch.usage
    for chc in ch.choices:
        d = chc.delta
        content += d.content or ""
        reasoning += getattr(d, "reasoning_content", None) or ""
        finish = chc.finish_reason or finish
check("stream content == non-stream", content and content == (r.choices[0].message.content or ""), f"{content[:60]!r} reasoning {len(reasoning)} chars, {r.usage.completion_tokens} tokens")
check("stream reasoning == non-stream", reasoning == (getattr(r.choices[0].message, "reasoning_content", None) or ""))
check("stream usage chunk", usage is not None and usage.completion_tokens == r.usage.completion_tokens, str(usage))

# 4. client disconnect: abandon a long stream, then a short request must be served promptly
s = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "Write a 3000 word essay about the sea."}], temperature=0,
                              max_tokens=3000, stream=True)
n = 0
for ch in s:
    n += 1
    if n > 20:
        break
s.close()
t = time.time()
chat([{"role": "user", "content": "Say ok."}], max_tokens=20, reasoning_effort="low")
check("disconnect frees the engine", time.time() - t < 30, f"{time.time() - t:.1f} s")

# 5. tool calls: non-stream, stream (arguments identical), multi-turn with the tool result
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
q = [{"role": "user", "content": "What's the weather in Paris for the next 2 days? Use the tool."}]
r, _ = chat(q, tools=tools, max_tokens=3000, reasoning_effort="low")
calls = r.choices[0].message.tool_calls or []
check("tool call", r.choices[0].finish_reason == "tool_calls" and calls and calls[0].function.name == "get_weather",
      calls[0].function.arguments if calls else repr(r.choices[0].message.content))
s = c.chat.completions.create(model=M, messages=q, tools=tools, temperature=0, max_tokens=3000, reasoning_effort="low", stream=True)
sargs, sname, sfin = {}, {}, None
for ch in s:
    for chc in ch.choices:
        for tc in chc.delta.tool_calls or []:
            if tc.function.name:
                sname[tc.index] = tc.function.name
            sargs[tc.index] = sargs.get(tc.index, "") + (tc.function.arguments or "")
        sfin = chc.finish_reason or sfin
check("stream tool call == non-stream", calls and sargs.get(0) == calls[0].function.arguments and sname.get(0) == "get_weather" and sfin == "tool_calls",
      str(sargs))
if calls:
    q2 = q + [{"role": "assistant", "content": r.choices[0].message.content, "tool_calls": [tc.model_dump() for tc in calls]},
              {"role": "tool", "tool_call_id": calls[0].id, "content": json.dumps({"city": "Paris", "forecast": ["sunny 21C", "rain 17C"]})}]
    r3, t3 = chat(q2, tools=tools, max_tokens=3000, reasoning_effort="low")
    check("tool result turn", r3.choices[0].finish_reason == "stop" and ("21" in (r3.choices[0].message.content or "") or "sun" in (r3.choices[0].message.content or "").lower()),
          f"cached {r3.usage.prompt_tokens_details.cached_tokens}/{r3.usage.prompt_tokens}: {(r3.choices[0].message.content or '')[:100]!r}")
print("ALL PASS" if ok else "SOME FAILED")
