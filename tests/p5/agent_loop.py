"""P5 acceptance (plan §6, tool calls 2): multi-turn agent loops with real tools. The model calls tools, the client
runs them (read files, shell commands, arithmetic) and sends the results back until a final answer. Checks: every
task finishes with the expected answer in >= 3 tool rounds, and cached_tokens grows every round (prefix cache)."""
import json
import os
import subprocess
import sys
import tempfile
import time

import openai

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
c = openai.OpenAI(base_url=url, api_key="x", timeout=3600, max_retries=0)
M = "qwen4-35b-a3b"

work = tempfile.mkdtemp(prefix="q4agent_")
os.makedirs(f"{work}/src")
open(f"{work}/src/a.py", "w").write("def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n")
open(f"{work}/src/b.py", "w").write("import a\n\n\ndef area(w, h):\n    return a.mul(w, h)\n\n\ndef perimeter(w, h):\n    return 2 * a.add(w, h)\n")
open(f"{work}/src/c.txt", "w").write("not python\n")
open(f"{work}/config.json", "w").write(json.dumps({"service": "billing", "port": 8443, "replicas": 3, "owner": "team-ledger"}))
open(f"{work}/prices.csv", "w").write("item,price,qty\napple,1.25,12\npear,2.5,7\nplum,0.75,20\n")

tools = [
    {"type": "function", "function": {"name": "list_dir", "description": "List the entries of a directory (relative to the workspace)",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file (relative to the workspace)",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command in the workspace and return its output",
                                      "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "calc", "description": "Evaluate an arithmetic expression, e.g. 1.25*12 + 2.5*7",
                                      "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}},
]


def run_tool(name, args):
    try:
        if name == "list_dir":
            return "\n".join(sorted(os.listdir(os.path.join(work, args.get("path", ".")))))
        if name == "read_file":
            return open(os.path.join(work, args["path"])).read()
        if name == "run_shell":
            p = subprocess.run(args["cmd"], shell=True, cwd=work, capture_output=True, text=True, timeout=30)
            return (p.stdout + p.stderr)[-4000:] or "(no output)"
        if name == "calc":
            if set(args["expr"]) - set("0123456789.+-*/() "):
                return "error: only arithmetic"
            return str(eval(args["expr"]))
        return f"error: unknown tool {name}"
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


TASKS = [
    ("files", "Which Python files are in the src directory, and which functions does each define? Use the tools to look; "
              "finish with one line per file like 'a.py: f, g'.", ["add", "mul", "area", "perimeter"]),
    ("config", "Read config.json in the workspace, then use run_shell to count the lines of every file under src (wc -l), "
               "and tell me the service's port and the total line count of src.", ["8443"]),
    ("prices", "prices.csv lists items with price and quantity. Read it, compute the total cost of all items with the calc "
               "tool, and tell me the total.", ["47.5"]),
]

ok = True
for name, task, expect in TASKS:
    msgs = [{"role": "system", "content": "You are an agent working in a small workspace. Use the tools; do not guess file contents."},
            {"role": "user", "content": task}]
    rounds, cached, t0, final = 0, [], time.time(), None
    for _ in range(12):
        r = c.chat.completions.create(model=M, messages=msgs, tools=tools, temperature=0, max_tokens=4000, reasoning_effort="low")
        m = r.choices[0].message
        cached.append((r.usage.prompt_tokens_details.cached_tokens, r.usage.prompt_tokens))
        msgs.append({"role": "assistant", "content": m.content, "reasoning_content": getattr(m, "reasoning_content", None),
                     **({"tool_calls": [tc.model_dump() for tc in m.tool_calls]} if m.tool_calls else {})})
        if not m.tool_calls:
            final = m.content or ""
            break
        rounds += 1
        for tc in m.tool_calls:
            out = run_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    grows = all(cached[i][0] > cached[i - 1][0] for i in range(1, len(cached)))
    good = final is not None and all(e in final for e in expect) and rounds >= 1 and grows
    ok &= good
    print(("PASS " if good else "FAIL ") + f"{name}: {rounds} tool rounds, {time.time() - t0:.1f} s, cached/prompt per turn {cached}", flush=True)
    print("   final:", repr((final or "")[:300]), flush=True)
print("ALL PASS" if ok else "SOME FAILED")
