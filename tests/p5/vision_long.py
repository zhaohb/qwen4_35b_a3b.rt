"""Long agent-style request with a screenshot (the Q4RT Studio turn that lost the device): ~6k tokens of tool
definitions and text, a 1400x900 PNG as an image_url data URL, thinking off. Usage: vision_long.py [base] [n]"""
import base64
import io
import sys

from openai import OpenAI
from PIL import Image, ImageDraw

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011/v1"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1
im = Image.new("RGB", (1400, 900), (245, 245, 250))
d = ImageDraw.Draw(im)
for i in range(0, 900, 22):
    d.text((20, i), f"line {i // 22}: def handler_{i}(req): return process(req.body, timeout={i})", fill=(30, 30, 30))
d.rectangle((900, 100, 1300, 500), outline=(200, 40, 40), width=4)
d.ellipse((950, 550, 1250, 850), fill=(40, 120, 200))
buf = io.BytesIO()
im.save(buf, "PNG")
url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
tools = []
for k in range(23):
    tools.append({"type": "function", "function": {
        "name": f"tool_{k}",
        "description": f"Tool number {k}. " + "It reads, writes or searches files in the workspace and returns a structured result with paths, line numbers and excerpts. " * 6,
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "workspace-relative path"},
                                                         "query": {"type": "string", "description": "text or regex"},
                                                         "limit": {"type": "integer", "description": "maximum results"}},
                       "required": ["path"]}}})
msgs = [
    {"role": "system", "content": "You are a coding agent working in a repository. " * 40},
    {"role": "user", "content": "Look at the project layout and tell me what the main module does."},
    {"role": "assistant", "content": "I will inspect the repository structure first."},
    {"role": "user", "content": [{"type": "text", "text": "Here is a screenshot of the editor. What is in the red box and what function is shown on line 12?"},
                                 {"type": "image_url", "image_url": {"url": url}}]},
]
cl = OpenAI(base_url=BASE, api_key="x", timeout=900)
for i in range(N):
    r = cl.chat.completions.create(model="x", messages=msgs, tools=tools, max_tokens=200, temperature=0,
                                   extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    u = r.usage
    print(f"run {i}: prompt {u.prompt_tokens} completion {u.completion_tokens} cached {getattr(u.prompt_tokens_details, 'cached_tokens', None)}:",
          (r.choices[0].message.content or "")[:150].replace("\n", " "), r.choices[0].message.tool_calls and "tool_calls")
