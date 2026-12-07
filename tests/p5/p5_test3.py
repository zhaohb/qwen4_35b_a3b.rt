"""P5 server checks, part 3: min_tokens / ignore_eos, response_format, /detokenize, system_fingerprint."""
import json
import sys
import urllib.request

import openai

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
root = url.rsplit("/v1", 1)[0]
c = openai.OpenAI(base_url=url, api_key="x", timeout=1800, max_retries=0)
M = "qwen4-35b-a3b"
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


def post(path, body):
    r = urllib.request.Request(root + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))


q = [{"role": "user", "content": "Say ok."}]
r = c.chat.completions.create(model=M, messages=q, temperature=0, max_tokens=50, reasoning_effort="none")
n0 = r.usage.completion_tokens
r = c.chat.completions.create(model=M, messages=q, temperature=0, max_tokens=50, reasoning_effort="none", extra_body={"min_tokens": 12})
check("min_tokens", r.usage.completion_tokens >= 12, f"{n0} -> {r.usage.completion_tokens} tokens")
r = c.chat.completions.create(model=M, messages=q, temperature=0, max_tokens=30, reasoning_effort="none", extra_body={"ignore_eos": True})
check("ignore_eos", r.usage.completion_tokens == 30 and r.choices[0].finish_reason == "length", f"{r.usage.completion_tokens} tokens")
check("system_fingerprint", (r.system_fingerprint or "").startswith("q4rt-"), r.system_fingerprint)

r = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "Give a fictional person's name and age."}], temperature=0, max_tokens=300,
                              reasoning_effort="none", response_format={"type": "json_object"})
txt = r.choices[0].message.content or ""
try:
    json.loads(txt.strip().removeprefix("```json").removesuffix("```"))
    valid = True
except ValueError:
    valid = False
check("response_format json_object", valid, repr(txt[:100]))
schema = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"}}, "required": ["city", "population"]}
r = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "Largest city of Japan and its population."}], temperature=0, max_tokens=300,
                              reasoning_effort="none", response_format={"type": "json_schema", "json_schema": {"name": "c", "schema": schema}})
txt = r.choices[0].message.content or ""
try:
    v = json.loads(txt.strip().removeprefix("```json").removesuffix("```"))
    valid = isinstance(v, dict) and "city" in v and "population" in v
except ValueError:
    valid = False
check("response_format json_schema", valid, repr(txt[:100]))
try:
    c.chat.completions.create(model=M, messages=q, max_tokens=5, response_format={"type": "json_schema", "json_schema": {"name": "c", "schema": schema, "strict": True}})
    check("strict json_schema rejected", False)
except openai.BadRequestError:
    check("strict json_schema rejected", True)

ids = post("/tokenize", {"prompt": "Hello, 世界! 🌍"})["tokens"]
check("detokenize round trip", post("/detokenize", {"tokens": ids})["prompt"] == "Hello, 世界! 🌍", str(ids))
print("ALL PASS" if ok else "SOME FAILED")
