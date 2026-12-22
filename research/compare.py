"""Compare the two text paths on a small fixed sample. This is a regression check."""

import argparse
from pathlib import Path

import torch
from audit import MODEL
from projections import Device
from smoke import GlobalQ4, load_bf16, packed_decoder
from transformers import AutoConfig, AutoTokenizer

SAMPLE = '''def lower_bound(values, target):
    """Return the first index whose value is at least target."""
    lo, hi = 0, len(values)
    while lo < hi:
        mid = (lo + hi) // 2
        if values[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo

assert lower_bound([2, 3, 3, 7], 3) == 1
assert lower_bound([], 2) == 0
'''


def packed_logits(root, inputs):
    config = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    with Device() as device:
        device.load(root)
        model, head = packed_decoder(device, config)
        states = model(input_ids=inputs, cache=GlobalQ4(config=config), use_cache=True)
        raw = head(states.last_hidden_state) * config.output_multiplier
        cap = config.final_logit_softcapping
        return (torch.tanh(raw / cap) * cap).float()[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "Models" / "meta-models")
    root = parser.parse_args().root
    base, packed = root / MODEL, root / (MODEL + "-INT4")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    ids = [tokenizer.bos_token_id] + tokenizer.encode(SAMPLE, add_special_tokens=False)
    x = torch.tensor([ids])
    torch.set_num_threads(4)
    quantized = packed_logits(packed, x)
    torch.set_num_threads(16)
    model = load_bf16(base)
    reference = model(input_ids=x, use_cache=False).logits[0].float()

    # Only positions with a known next token. Each model receives the same prefix.
    ref = reference[:-1].double().log_softmax(-1)
    test = quantized[:-1].double().log_softmax(-1)
    if not (torch.isfinite(ref).all() and torch.isfinite(test).all()):
        raise ValueError("Nonfinite log probabilities")
    matches = (ref.argmax(-1) == test.argmax(-1)).sum().item()
    kl = (ref.exp() * (ref - test)).sum(-1)
    print(f"Top-1 agreement {matches}/{len(kl)}, mean KL(BF16 || INT4) {kl.mean():.6f} nats")
    for label, lp in (("BF16", ref), ("INT4", test)):
        loss = torch.nn.functional.nll_loss(lp, x[0, 1:])
        print(f"{label} next-token cross-entropy {loss:.6f} nats")


if __name__ == "__main__":
    main()
