"""Reproducible text checks for the Glimmer 1.5 checkpoints. No network or server."""

import argparse
from pathlib import Path

import torch
from audit import MODEL
from projections import CHUNK, Device, PackedLinear, unpack
from transformers import AutoConfig, AutoTokenizer, DynamicCache, MuseGlimmerForConditionalGeneration
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
)


class Embeddings(torch.nn.Module):
    """Unpack only the input rows on CPU. Keep the decoder's embedding norm."""

    def __init__(self, device, norm):
        super().__init__()
        self.norm = norm
        prefix = "model.language_model.embed_tokens.weight"
        self.codes, self.scale, self.offset = (
            device.tensors[prefix + ext] for ext in ("_packed", "_scale", "_offset")
        )

    def forward(self, ids):
        codes = unpack(self.codes[ids]).float().unflatten(-1, (-1, 256))
        offset = self.offset[ids].float().unsqueeze(-1)
        scale = self.scale[ids].float().unsqueeze(-1)
        return self.norm(((codes + offset) * scale).flatten(-2).bfloat16())


def q4_roundtrip(x):
    groups = x.float().unflatten(-1, (-1, 32))
    low, high = groups.amin(-1, keepdim=True), groups.amax(-1, keepdim=True)
    span = torch.where(high > low, high - low, high.abs())
    scale = (span / 15).clamp(min=2**-24).half().float()
    offset = (low / scale).half().float()
    codes = (groups / scale - offset).round().clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2).bfloat16()


class GlobalQ4(DynamicCache):
    """Emulate the Q4 grid on global K and V. Store the result in BF16 on the CPU."""

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx % 4 == 3:
            key_states = q4_roundtrip(key_states)
            value_states = q4_roundtrip(value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def packed_decoder(device, config):
    config._attn_implementation = "eager"
    with torch.device("meta"):
        decoder = MuseGlimmerTextModel(config)
    decoder.rotary_emb = MuseGlimmerTextRotaryEmbedding(config)
    decoder.embed_tokens = Embeddings(device, decoder.embed_tokens.embed_norm)
    for name, module in list(decoder.named_modules()):
        prefix = "model.language_model." + name
        if isinstance(module, torch.nn.Linear):
            packed = PackedLinear(device, prefix)
            if (packed.rows, packed.width) != module.weight.shape:
                raise ValueError(f"Projection shape mismatch at {prefix}")
            decoder.set_submodule(name, packed)
        elif getattr(module, "weight", None) is not None:
            value = device.tensors[prefix + ".weight"]
            if value.shape != module.weight.shape:
                raise ValueError(f"Norm shape mismatch at {prefix}")
            module.weight = torch.nn.Parameter(value, requires_grad=False)
    if any(t.is_meta for t in decoder.parameters()):
        raise ValueError("Some decoder parameters were not loaded")
    return decoder.eval(), PackedLinear(device, "lm_head")


def chat_ids(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        reasoning_effort="low",
        add_generation_prompt=True,
        current_date="2026-12-19",
        return_dict=True,
    )["input_ids"]


def top5(logits):
    if logits.shape != (202048,) or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    print("Top 5 (token ID, logit)", [(int(t), float(logits[t])) for t in logits.topk(5).indices])


def load_bf16(root):
    model, info = MuseGlimmerForConditionalGeneration.from_pretrained(
        root,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Unexpected loading result {info}")
    model.eval()
    print(f"BF16 model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


def check_bf16(root, cases):
    model = load_bf16(root)
    for name, ids, expected in cases:
        print(name, len(ids), "prompt tokens")
        outputs = model(input_ids=torch.tensor([ids]), logits_to_keep=1, use_cache=False)
        logits = outputs.logits[0, -1].float()
        top5(logits)
        if int(logits.argmax()) != expected:
            raise ValueError(f"Unexpected first token for {name}")


def check_int4(root, tokenizer, cases, window, benchmark):
    config = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    with Device() as device:
        device.load(root)
        device.try_cache_allocation()
        for name in (
            "lm_head",
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.0.mlp.down_proj",
        ):
            PackedLinear(device, name).compare()
        model, head = packed_decoder(device, config)
        if benchmark:
            device.benchmark(model, head)
        if window:
            records = "\n".join(
                f"Log entry {i:03d}. Batch {i % 5} has passed routine inspection." for i in range(180)
            )
            ids = chat_ids(
                tokenizer,
                "The secret word is marigold. Remember that word. Here are some records.\n"
                + records
                + "\nWhat was the secret word at the start? Reply with just the word.",
            )
            if "marigold" not in tokenizer.decode(ids[:-2048]) or "marigold" in tokenizer.decode(
                ids[-2048:]
            ):
                raise ValueError("Retrieval key must be outside the final window")
            cases.append(("window", ids, 328))

        for name, ids, expected in cases:
            print(name, len(ids), "prompt tokens")
            cache = GlobalQ4(config=config)

            def step(tokens, cache=cache):
                out = model(input_ids=torch.tensor([tokens]), cache=cache, use_cache=True)
                raw = head(out.last_hidden_state[:, -1]) * config.output_multiplier
                cap = config.final_logit_softcapping
                return (torch.tanh(raw / cap) * cap).float()[0]

            start = 0
            while start < len(ids):
                stop = min(len(ids), start + CHUNK)
                if start < 2047 <= stop:
                    stop = 2047
                elif start in (2047, 2048):
                    stop = start + 1
                logits = step(ids[start:stop])
                for i, layer in enumerate(cache.layers):
                    count = stop if i % 4 == 3 else min(2047, stop)
                    if layer.keys.size(-2) != count or layer.values.size(-2) != count:
                        raise ValueError(f"Unexpected cache length at {stop} in layer {i}")
                if stop in (2047, 2048, 2049):
                    print(
                        f"After {stop} tokens, local history {cache.layers[0].keys.size(-2)}, "
                        f"global history {cache.layers[3].keys.size(-2)}"
                    )
                start = stop
            top5(logits)
            if int(logits.argmax()) != expected:
                raise ValueError(f"Unexpected first token for {name}")
            if name == "raw":
                continue
            generated = []
            for _ in range(96):
                token = int(logits.argmax())
                generated.append(token)
                if token in (200001, 200008):
                    break
                logits = step([token])
            else:
                raise ValueError("No end of turn in 96 generated tokens")
            answer = tokenizer.decode(generated).rpartition("to=user<|message|>")[2]
            answer = answer.split("<|eot|>")[0].split("<|end_of_text|>")[0].strip()
            if answer.casefold().rstrip(".") != ("paris" if name == "chat" else "marigold"):
                raise ValueError(f"Unexpected answer for {name}")
            print("Final answer", answer)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["bf16", "int4"])
    parser.add_argument("--root", type=Path, default=Path.home() / "Models" / "meta-models")
    parser.add_argument("--window", action="store_true", help="also exercise INT4 beyond 2,048 tokens")
    parser.add_argument("--benchmark", action="store_true", help="time just the 417 CUDA projections")
    args = parser.parse_args()
    if (args.window or args.benchmark) and args.variant != "int4":
        parser.error("--window and --benchmark apply to int4")
    torch.manual_seed(1)
    torch.set_num_threads(16 if args.variant == "bf16" else 4)
    root = args.root / (MODEL if args.variant == "bf16" else MODEL + "-INT4")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    raw = [tokenizer.bos_token_id] + tokenizer.encode(
        "The capital of France is", add_special_tokens=False
    )
    chat = chat_ids(tokenizer, "What is the capital of France? Answer with the city name only.")
    cases = [("raw", raw, 13796), ("chat", chat, 328)]
    if args.variant == "bf16":
        check_bf16(root, cases)
    else:
        check_int4(root, tokenizer, cases, args.window, args.benchmark)


if __name__ == "__main__":
    main()
