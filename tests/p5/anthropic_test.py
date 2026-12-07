"""Anthropic Messages API (/v1/messages) checks with the anthropic Python client: text, thinking on / off, tool use
round trip with tool_result, streaming events == non-streaming content."""
import json
import sys

import anthropic

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011"
c = anthropic.Anthropic(base_url=base, api_key="x", timeout=1800, max_retries=0)
M = "qwen4-35b-a3b"
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


r = c.messages.create(model=M, max_tokens=300, extra_body={"temperature": 0}, thinking={"type": "disabled"}, system="Answer briefly.",
                      messages=[{"role": "user", "content": "What is the capital of France?"}])
txt = "".join(b.text for b in r.content if b.type == "text")
check("text, thinking disabled", "Paris" in txt and r.stop_reason == "end_turn" and not any(b.type == "thinking" for b in r.content), repr(txt[:80]))

r = c.messages.create(model=M, max_tokens=2000, extra_body={"temperature": 0}, messages=[{"role": "user", "content": "Is 91 prime? One line."}])
kinds = [b.type for b in r.content]
check("thinking block", kinds[:1] == ["thinking"] and "text" in kinds, str(kinds) + " " + repr([b.text for b in r.content if b.type == "text"][0][:80] if "text" in kinds else ""))

tools = [{"name": "get_weather", "description": "Current weather of a city", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
msgs = [{"role": "user", "content": "What's the weather in Rome? Use the tool."}]
r = c.messages.create(model=M, max_tokens=2000, extra_body={"temperature": 0}, tools=tools, thinking={"type": "disabled"}, messages=msgs)
tu = [b for b in r.content if b.type == "tool_use"]
check("tool_use", r.stop_reason == "tool_use" and tu and tu[0].name == "get_weather" and tu[0].input.get("city") == "Rome", str([(b.name, b.input) for b in tu]))
if tu:
    msgs += [{"role": "assistant", "content": [b.model_dump() for b in r.content]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0].id, "content": json.dumps({"temp_c": 24, "sky": "clear"})}]}]
    r2 = c.messages.create(model=M, max_tokens=2000, extra_body={"temperature": 0}, tools=tools, thinking={"type": "disabled"}, messages=msgs)
    txt = "".join(b.text for b in r2.content if b.type == "text")
    check("tool_result turn", r2.stop_reason == "end_turn" and "24" in txt, f"cache_read {r2.usage.cache_read_input_tokens}, {txt[:80]!r}")

r = c.messages.create(model=M, max_tokens=300, extra_body={"temperature": 0}, tool_choice={"type": "tool", "name": "get_weather"}, tools=tools, thinking={"type": "disabled"},
                      messages=[{"role": "user", "content": "Hello!"}])
check("tool_choice tool", any(b.type == "tool_use" and b.name == "get_weather" for b in r.content), str([b.type for b in r.content]))

req = dict(model=M, max_tokens=1500, extra_body={"temperature": 0}, messages=[{"role": "user", "content": "Name two moons of Jupiter. Short."}])
r = c.messages.create(**req)
events, think, text = [], "", ""
with c.messages.stream(**req) as s:
    for e in s:
        events.append(e.type)
        if e.type == "content_block_delta":
            think += getattr(e.delta, "thinking", "") or ""
            text += getattr(e.delta, "text", "") or ""
    final = s.get_final_message()
nt = "".join(b.text for b in r.content if b.type == "text")
nth = "".join(b.thinking for b in r.content if b.type == "thinking")
check("stream text == non-stream", text == nt and think == nth, f"{text[:60]!r}")
check("stream events", events[0] == "message_start" and events[-1] == "message_stop" and "content_block_start" in events and final.stop_reason == "end_turn",
      str(sorted(set(events))))
print("ALL PASS" if ok else "SOME FAILED")
