"""Vision reference (P7): transformers 5.26 Qwen2VLImageProcessor + Qwen4MoeVisionModel (bf16, CPU) on an image.

    oracle-venv/bin/python tools/oracle/vision_ref.py <model_dir> <image> <out_dir> [--make-test-image]

Writes into out_dir: pixel_values.f32 (patches x 1536), grid.json ({grid_thw, n_patches}), embeds.f32 (n/4 x 2048,
the merger output = the LLM's image-token embeddings), embed0.f32 (patch embed + position embedding) and
block0.f32 (after vision block 0), for checking the engine's preprocessing and its GPU vision tower.
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from transformers import AutoConfig
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen4_moe import modeling_qwen4_moe as M


def make_test_image(path):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (640, 480), (235, 240, 250))
    d = ImageDraw.Draw(im)
    d.ellipse((60, 60, 260, 260), fill=(220, 30, 30))
    d.rectangle((360, 80, 580, 300), fill=(30, 70, 200))
    d.polygon([(120, 440), (300, 300), (480, 440)], fill=(40, 170, 60))
    for i in range(0, 640, 40):
        d.line((i, 470, i + 20, 470), fill=(0, 0, 0), width=3)
    im.save(path)


def load_visual(model_dir, cfg):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    vis = M.Qwen4MoeVisionModel._from_config(cfg.vision_config, torch_dtype=torch.bfloat16)
    sd = {}
    for name, fname in idx.items():
        if not name.startswith("model.visual."):
            continue
        path = os.path.join(model_dir, fname)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            v = hdr[name]
            f.seek(8 + n + v["data_offsets"][0])
            raw = f.read(v["data_offsets"][1] - v["data_offsets"][0])
        t = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).reshape(v["shape"])
        sd[name[len("model.visual."):]] = t
    missing, unexpected = vis.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in m or "inv_freq" in m for m in missing), (missing, unexpected)
    return vis.eval()


def main():
    model_dir, img, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    if "--make-test-image" in sys.argv:
        make_test_image(img)
    from PIL import Image

    proc = Qwen2VLImageProcessor.from_pretrained(model_dir)
    bf = proc(images=[Image.open(img).convert("RGB")], return_tensors="pt")
    pv, grid = bf["pixel_values"].float(), bf["image_grid_thw"]
    pv.numpy().astype(np.float32).tofile(os.path.join(out, "pixel_values.f32"))
    json.dump({"grid_thw": grid[0].tolist(), "n_patches": int(pv.shape[0])}, open(os.path.join(out, "grid.json"), "w"))
    cfg = AutoConfig.from_pretrained(model_dir)
    vis = load_visual(model_dir, cfg)
    acts = {}
    vis.blocks[0].register_forward_hook(lambda m, i, o: acts.__setitem__("block0", (o[0] if isinstance(o, tuple) else o).float()))
    vis.blocks[0].register_forward_pre_hook(lambda m, a, kw: acts.__setitem__("embed0", (a[0] if a else kw["hidden_states"]).float()), with_kwargs=True)
    with torch.no_grad():
        o = vis(pv.to(torch.bfloat16), grid_thw=grid)
    emb = o.pooler_output
    emb = torch.cat(emb, 0) if isinstance(emb, (list, tuple)) else emb
    emb.float().numpy().tofile(os.path.join(out, "embeds.f32"))
    acts["embed0"].numpy().tofile(os.path.join(out, "embed0.f32"))
    acts["block0"].numpy().tofile(os.path.join(out, "block0.f32"))
    print(json.dumps({"grid_thw": grid[0].tolist(), "patches": int(pv.shape[0]), "embeds": list(emb.shape)}))


if __name__ == "__main__":
    main()
