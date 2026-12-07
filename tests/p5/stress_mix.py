"""Mixed concurrent load for the multi-slot server: threads issue random requests (short / long / image / tools /
sampling / streaming / cancelled mid-stream) for a duration. Usage: stress_mix.py [base] [threads] [seconds]"""
import base64
import io
import random
import sys
import threading
import time

from openai import OpenAI
from PIL import Image, ImageDraw

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
T = int(sys.argv[2]) if len(sys.argv) > 2 else 8
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 1200


def image(w, h, seed):
    r = random.Random(seed)
    im = Image.new("RGB", (w, h), (r.randrange(256), r.randrange(256), r.randrange(256)))
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x, y = r.randrange(w), r.randrange(h)
        d.rectangle((x, y, x + r.randrange(20, 300), y + r.randrange(20, 300)), fill=(r.randrange(256), r.randrange(256), r.randrange(256)))
    for i in range(0, h, 24):
        d.text((10, i), f"row {i}: value={r.randrange(10**6)}", fill=(0, 0, 0))
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


TOOLS = [{"type": "function", "function": {"name": f"tool_{k}", "description": "Reads or writes workspace files. " * 8,
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}} for k in range(20)]
cl = OpenAI(base_url=BASE, api_key="x", timeout=900)
stats = {"ok": 0, "err": 0, "cancel": 0, "tokens": 0}
lock = threading.Lock()
stop = time.time() + DUR


def worker(i):
    r = random.Random(i * 7919)
    while time.time() < stop:
        kind = r.choice(["short", "long", "image", "tools", "short", "image_big"])
        msgs = [{"role": "user", "content": f"Request {r.randrange(10**9)}: write a short paragraph about topic {r.randrange(1000)}."}]
        kw = dict(model="x", max_tokens=r.choice([16, 64, 200]), temperature=r.choice([0, 0, 0.7]))
        if kind == "long":
            msgs.insert(0, {"role": "system", "content": f"Context {r.randrange(10**9)}. " + "The repository contains many modules and tests. " * r.randrange(50, 700)})
        if kind in ("image", "image_big"):
            w, h = (1400, 900) if kind == "image_big" else (r.randrange(200, 900), r.randrange(200, 700))
            msgs[-1]["content"] = [{"type": "text", "text": "Describe this image briefly."}, {"type": "image_url", "image_url": {"url": image(w, h, r.randrange(10**9))}}]
        if kind == "tools":
            kw["tools"] = TOOLS
            msgs[-1]["content"] = "Read the file README.md using a tool."
        if r.random() < 0.3:
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        cancel = r.random() < 0.15
        try:
            n = 0
            stream = cl.chat.completions.create(messages=msgs, stream=True, **kw)
            for ch in stream:
                if ch.choices and (ch.choices[0].delta.content or getattr(ch.choices[0].delta, "reasoning_content", None)):
                    n += 1
                if cancel and n >= 5:
                    stream.close()
                    break
            with lock:
                stats["cancel" if cancel else "ok"] += 1
                stats["tokens"] += n
        except Exception as e:
            with lock:
                stats["err"] += 1
            print(f"thread {i} {kind}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(2)


th = [threading.Thread(target=worker, args=(i,)) for i in range(T)]
t0 = time.time()
for t in th:
    t.start()
while any(t.is_alive() for t in th):
    time.sleep(60)
    print(f"{time.time() - t0:.0f} s: {stats}", flush=True)
print("STRESS", stats)
