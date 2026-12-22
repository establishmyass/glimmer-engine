"""Teacher-forcing comparison of native CUDA and independent Transformers references."""

import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from compare import SAMPLE, packed_logits
from smoke import load_bf16


@torch.inference_mode()
def main():
    root = Path(os.getenv("GLIMMER_MODEL", Path.home() / "Models/meta-models/Muse-Glimmer-1.5-30B-INT4"))
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ids = [tok.bos_token_id] + tok.encode(SAMPLE, add_special_tokens=False)
    x = torch.tensor([ids])
    torch.set_num_threads(4)
    raw = subprocess.check_output(["build/glimmer-teacher"], input=" ".join(map(str, ids)).encode())
    native = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(len(ids), 202048)
    y = native[:-1].double().log_softmax(-1)
    print("Native CE", torch.nn.functional.nll_loss(y, x[0, 1:]).item(), flush=True)
    for label in ("INT4", "BF16"):
        if label == "BF16":
            if "--bf16" not in sys.argv:
                continue
            torch.set_num_threads(16)
            model = load_bf16(root.with_name("Muse-Glimmer-1.5-30B"))
            reference = model(input_ids=x, use_cache=False).logits[0].float()
        else:
            reference = packed_logits(root, x)
        p = reference[:-1].double().log_softmax(-1)
        kl = (p.exp() * (p - y)).sum(-1)
        top = (p.argmax(-1) == y.argmax(-1)).sum().item()
        print(
            f"{label} vs. native CUDA. Top-1 {top}/{len(kl)}, mean KL {kl.mean():.6f} nats, max KL {kl.max():.6f}",
            flush=True,
        )
        assert kl.isfinite().all() and float(kl.mean()) < 0.04 and top >= len(kl) * 0.94


if __name__ == "__main__":
    main()
