"""Image prompt check (P7): transformers' text model (qwen4_oracle.build, lazy experts, bf16) teacher-forced on an
engine reply to an image prompt. The image tokens' embeddings are transformers' own vision tower output
(vision_ref.py embeds.f32) and the positions are get_rope_index's 3D M-RoPE positions.

    oracle-venv/bin/python tools/oracle/vision_tf.py <model_dir> <ids.json from q4rt vision-chat --ids> <embeds.f32> <grid h> <grid w>

Prints, per reply step, whether the engine's token is transformers' argmax (with the top-2 margin where not).
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qwen4_oracle as Q  # noqa: E402

IMAGE_PAD = 248056


def main():
    model_dir, ids_path, emb_path, gh, gw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    rec = json.loads([l for l in open(ids_path) if l.startswith("{")][-1])
    prompt, reply = rec["prompt"], rec["reply"]
    ids = prompt + reply[:-1]
    torch.set_num_threads(16)
    model, tc, _ = Q.build(model_dir, dtype=torch.bfloat16)
    emb = model.model.embed_tokens(torch.tensor([ids]))
    img = torch.from_numpy(np.fromfile(emb_path, dtype=np.float32)).view(-1, emb.shape[-1]).to(torch.bfloat16)
    mask = torch.tensor(ids) == IMAGE_PAD
    assert int(mask.sum()) == img.shape[0], (int(mask.sum()), img.shape)
    emb[0, mask] = img
    # get_rope_index (one image): text +1, image (s, s + r, s + c) on the merged grid, then s + max(h, w)
    lh, lw = gh // 2, gw // 2
    pos = np.zeros((3, len(ids)), dtype=np.int64)
    cur, i = 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_PAD:
            for r in range(lh):
                for c in range(lw):
                    pos[:, i] = (cur, cur + r, cur + c)
                    i += 1
            cur += max(lh, lw)
        else:
            pos[:, i] = cur
            cur += 1
            i += 1
    position_ids = torch.from_numpy(pos)[:, None, :]
    with torch.no_grad():
        out = model(inputs_embeds=emb, position_ids=position_ids, ple_input_ids=torch.tensor([ids]))
    logits = out.logits[0].float()
    n0 = len(prompt) - 1
    agree = 0
    for j, t in enumerate(reply):
        v, k = torch.topk(logits[n0 + j], 2)
        ok = int(k[0]) == t
        agree += ok
        if not ok:
            print(f"step {j}: engine {t} vs transformers {int(k[0])} (top-2 {int(k[0])}:{float(v[0]):.2f} {int(k[1])}:{float(v[1]):.2f}, engine's logit {float(logits[n0 + j][t]):.2f})")
    print(json.dumps({"reply_tokens": len(reply), "argmax_agree": agree}))


if __name__ == "__main__":
    main()
