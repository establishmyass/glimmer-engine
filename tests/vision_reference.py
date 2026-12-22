"""Measure BF16 drift and check individual vision operations against PyTorch on CPU.

The end-to-end test includes the 1.5 positional layout, a partial right window,
temporal patch order, video pooling and both projection layers. The local
comparison feeds the same input to each implementation of every block.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

bf = torch.bfloat16
tower = "model.vision_tower."
H, W = 112, 504
h, w = H // 14, W // 14


def similarity(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1)


def compare(label, expected, actual, strict):
    scores = similarity(expected, actual)
    assert scores.isfinite().all()
    print(f"{label}   mean cosine {scores.mean():.7f}   min {scores.min():.7f}")
    if strict:
        assert float(scores.mean()) > 0.99 and float(scores.min()) > 0.95
    elif float(scores.mean()) <= 0.99 or float(scores.min()) <= 0.95:
        print("  Accumulated BF16 drift exceeds the isolated-operation tolerance.")


def run(trace, actual, t, alternate=False, strict=False):
    def recorded(i, name):
        buf = bytearray((trace / (name + str(i))).read_bytes())
        return torch.frombuffer(buf, dtype=bf)

    def both(i):
        return torch.stack([recorded(i, kind).reshape(h * w, -1) for kind in ("image", "video")])

    def product(x, weight, bias=None):
        if alternate:  # Same arithmetic, alternate accumulation order
            return F.linear(x.roll(1, -1), weight.roll(1, -1), bias)
        return F.linear(x, weight, bias)

    def norm(z, key):
        return F.layer_norm(z, (1536,), t[key + ".weight"], t[key + ".bias"], 1e-5)

    def linear(z, key):
        scale = t[key + ".weight_scale"].float().unsqueeze(-1)
        if key + ".weight_min" in t:
            p = t[key + ".weight_packed"]
            q = torch.stack([p & 15, p >> 4], dim=-1).reshape(*scale.shape[:2], 32)
            weight = q.float() * scale + t[key + ".weight_min"].float().unsqueeze(-1)
        else:
            weight = t[key + ".weight"].float().reshape(*scale.shape[:2], 32) * scale
        return product(z, weight.flatten(1).to(bf), t[key + ".bias"])

    y, x, c = torch.meshgrid(torch.arange(H), torch.arange(W), torch.arange(3), indexing="ij")
    first = ((x + 3) * (c + 2) + y * (c + 1)) % 256
    second = ((y + 7) * (c + 1) + x // 2) % 256
    pixels = torch.stack((first, first, first, second)).reshape(2, 2, h, 14, w, 14, 3)
    patches = pixels.permute(0, 2, 4, 1, 6, 3, 5).reshape(2, h * w, -1)
    patches = (patches.float() / 127.5 - 1).to(bf)
    assert torch.equal(patches, both(-5))
    state = product(patches, t[tower + "patch_embedder.patch_embedding.weight"])
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    grid = torch.stack(((xx + 0.5) * 2 / w - 1, (yy + 0.5) * 2 / h - 1), dim=-1)[None]
    table = t[tower + "patch_embedder.position_embedding_table.weight"].T.reshape(1, 1536, 32, 32)
    pos = F.grid_sample(table.float(), grid, mode="bilinear", align_corners=False)
    state += pos.flatten(2).transpose(1, 2).to(bf)
    state = norm(state, tower + "ln_pre")
    assert similarity(state, both(-2)).min() > 0.9999
    freq = torch.arange(0, 48, 2).float() / 48
    angles = ((torch.stack([xx, yy], dim=-1) + 1)[..., None] / (10000**freq)).reshape(1, 1, h * w, -1)
    rot = angles.repeat(1, 1, 1, 2)
    cos, sin = rot.cos().to(bf).float(), rot.sin().to(bf).float()
    windows = ((yy // 32) * 100 + xx // 32).flatten()

    def rope(z):
        x, y = z.float().chunk(2, dim=-1)
        return (z.float() * cos + torch.cat([-y, x], dim=-1) * sin).to(bf)

    def block(a, i):
        l = tower + f"layers.{i}."
        z = norm(a, l + "norm1")
        q, k, val = [
            linear(z, l + "attn." + name + "_proj").reshape(len(a), h * w, 16, 96).transpose(1, 2)
            for name in "qkv"
        ]
        scores = (rope(q) @ rope(k).transpose(2, 3)) * (96**-0.5)
        if i % 4 != 3 and i != 49:
            scores.masked_fill_(windows[:, None] != windows[None, :], -torch.inf)
        att = (scores.float().softmax(-1).to(bf) @ val).transpose(1, 2).reshape(len(a), h * w, 1536)
        a = a + linear(att, l + "attn.proj")
        z = norm(a, l + "norm2")
        return a + linear(F.gelu(linear(z, l + "mlp.fc1")), l + "mlp.fc2")

    errors = []
    for i in range(50):
        if alternate:
            state = block(state, i)
        else:
            # Two independent streams. One is a full CPU forward, the other
            # isolates a single block from the previous 49 rounding errors.
            paired = torch.cat((state, both(i - 1 if i else -2)))
            state, isolated = block(paired, i).chunk(2)
            errors.append(float(similarity(isolated, both(i)).min()))
    if not alternate:
        print(f"Worst individual layer cosine {min(errors):.8f}")
        assert min(errors) > 0.999

    def shuffle(a, i):
        z = norm(a, tower + "ln_post").reshape(h, w, 1536)
        if i:
            z = F.avg_pool2d(z.permute(2, 0, 1).float(), 2).to(bf).permute(1, 2, 0)
        sy, sx = z.shape[:2]
        return z.reshape(sy // 2, 2, sx // 2, 2, 1536).permute(0, 2, 4, 1, 3).reshape(-1, 6144)

    def projector(z):
        for name in ("fc1", "fc2"):
            z = F.gelu(product(z, t["model.vision_adapter." + name + ".weight"]))
        z = product(z, t["model.vision_projection.weight"]).float()
        return (z * torch.rsqrt(z.square().mean(1, keepdim=True) + 1e-5)).to(bf)

    outputs = []
    for i, name in enumerate(("image", "video")):
        output = projector(shuffle(state[i], i))
        outputs.append(output)
        gpu = actual[:72] if i == 0 else actual[72:]
        if not alternate:
            isolated = projector(shuffle(both(49)[i], i))
            compare(name + " isolated pooling and projector", isolated, gpu, True)
            compare(name + " full CPU vs GPU", output, gpu, strict)
        else:
            compare(name + " CPU vs CPU, reordered", output, gpu, False)
    return torch.cat(outputs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict", action="store_true", help="apply isolated-layer tolerance to the full forward"
    )
    parser.add_argument(
        "--sensitivity", action="store_true", help="also compare equivalent CPU accumulation orders"
    )
    args = parser.parse_args()
    torch.set_num_threads(12)
    root = Path(os.getenv("GLIMMER_MODEL", Path.home() / "Models/meta-models/Muse-Glimmer-1.5-30B-INT4"))
    tensors = load_file(root / "model-00004-of-00004.safetensors")
    with tempfile.TemporaryDirectory() as tmp:
        raw = subprocess.check_output(["build/glimmer-vision", "binary", tmp])
        actual = torch.frombuffer(bytearray(raw), dtype=bf).reshape(90, 6656)
        vector = run(Path(tmp), actual, tensors, strict=args.strict)
        if args.sensitivity:
            run(Path(tmp), vector, tensors, alternate=True)


if __name__ == "__main__":
    main()
