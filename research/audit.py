"""Offline size and layout checks for Meta's two Muse Glimmer 1.5 checkpoints."""

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

MODEL = "Muse-Glimmer-1.5-30B"
REFERENCE = Path(__file__).resolve().parents[1] / "reference"
GIB = 1 << 30


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_shard(path):
    with path.open("rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        check(0 < length <= 100_000_000, f"Invalid header length in {path}")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    cursor = 0
    for name, tensor in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        start, end = tensor["data_offsets"]
        width = {"BF16": 2, "F16": 2, "I8": 1, "U8": 1}[tensor["dtype"]]
        size = math.prod(tensor["shape"]) * width
        check(start == cursor and end == start + size, f"Bad extent for {name} in {path}")
        cursor = end
    check(cursor + 8 + length == path.stat().st_size, f"Unexpected length of {path}")
    return header


def inspect(root, sums, verify):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())
    expected = index["weight_map"]
    hashes = {
        name: digest
        for digest, name in (line.split() for line in (REFERENCE / sums).read_text().splitlines())
    }
    check(
        set(expected.values()) == {n for n in hashes if n.endswith(".safetensors")},
        f"Unexpected shard list in {root}",
    )
    if verify:
        for filename, digest in hashes.items():
            with (root / filename).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            check(actual == digest, f"SHA-256 mismatch for {root / filename}")
        print(f"{root.name} passed {len(hashes)} SHA-256 checks")

    tensors = {}
    sizes = Counter()
    for filename in sorted(set(expected.values())):
        for name, entry in read_shard(root / filename).items():
            check(name not in tensors and expected.get(name) == filename, f"Misplaced {name}")
            tensors[name] = entry["dtype"], tuple(entry["shape"])
            start, end = entry["data_offsets"]
            sizes["vision" if name.startswith("model.vision_") else "text"] += end - start
    check(tensors.keys() == expected.keys(), f"Missing tensors in {root}")
    check(sizes.total() == index["metadata"]["total_size"], f"Bad byte total in {root}")
    print(f"{root.name} has {len(tensors):,} tensors, {sizes.total():,} payload bytes")
    for key, size in sizes.items():
        print(f"  {key:6} {size:15,} bytes  {size / GIB:7.3f} GiB")
    return tensors, sizes


def check_packing(original, packed):
    """Derive each packed tensor's name, dtype and shape from its BF16 counterpart."""
    expected = {}
    counts = Counter()
    for name, (dtype, shape) in original.items():
        check(dtype == "BF16", f"Unexpected type for {name}")
        if len(shape) == 2 and name.startswith(("model.language_model.", "lm_head.")):
            scheme, group = "text Q4", 256
        elif name.startswith("model.vision_tower.layers.") and len(shape) == 2:
            q8 = name.endswith(("attn.v_proj.weight", "mlp.fc2.weight"))
            scheme, group = ("vision Q8" if q8 else "vision Q4"), 32
        else:
            expected[name] = dtype, shape
            counts["BF16"] += 1
            continue
        rows, width = shape
        check(width % group == 0, f"Partial group at {name}")
        counts[scheme] += 1
        expected[name + "_scale"] = "F16", (rows, width // group)
        if scheme == "vision Q8":
            expected[name] = "I8", shape
        else:
            expected[name + "_packed"] = "U8", (rows, width // 2)
            suffix = "_offset" if scheme == "text Q4" else "_min"
            expected[name + suffix] = "F16", (rows, width // group)
    for name, meta in expected.items():
        check(packed.get(name) == meta, f"Expected {name} {meta}, found {packed.get(name)}")
    check(expected.keys() == packed.keys(), "Extra packed tensors")
    print("Matched all logical tensors  " + ", ".join(f"{n} {k}" for k, n in counts.items()))


def budget(config, spec, sizes):
    layers = config["layer_types"]
    global_layers = [i for i, layer in enumerate(layers) if layer == "full_attention"]
    cache = spec["kv_cache"]
    check(global_layers == cache["layer_indices"], "Inconsistent global attention layers")
    local = len(layers) - len(global_layers)
    elements = 2 * config["num_key_value_heads"] * config["head_dim"]
    group = cache["group_size"]
    # A global group holds packed K or V codes plus one half scale and one half offset.
    stride = len(global_layers) * (elements // group) * (group * cache["bits"] // 8 + 4)
    print("Single sequence, GiB. Excludes workspaces, allocator overhead and drafting.")
    print("    tokens   BF16 KV   hybrid KV   INT4 text + hybrid   INT4 all + hybrid")
    for tokens in (32768, 131072, 262144, 524288, config["max_position_embeddings"]):
        ring = local * min(tokens, config["sliding_window"]) * elements * 2
        bf16 = ring + len(global_layers) * tokens * elements * 2
        hybrid = ring + tokens * stride
        print(
            f"{tokens:10,} {bf16 / GIB:9.3f} {hybrid / GIB:11.3f}"
            f" {(sizes['text'] + hybrid) / GIB:20.3f} {(sizes.total() + hybrid) / GIB:19.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "Models" / "meta-models")
    parser.add_argument(
        "--sha256", action="store_true", help="also hash the complete BF16 and INT4 snapshots"
    )
    args = parser.parse_args()
    base, quant = args.root / MODEL, args.root / (MODEL + "-INT4")
    original, _ = inspect(base, "SHA256SUMS", args.sha256)
    packed, sizes = inspect(quant, "INT4.SHA256SUMS", args.sha256)
    check_packing(original, packed)
    config = json.loads((base / "config.json").read_bytes())["text_config"]
    check(
        config == json.loads((quant / "config.json").read_bytes())["text_config"],
        "Text architectures do not match",
    )
    budget(config, json.loads((quant / "qat_quantization_spec.json").read_bytes()), sizes)


if __name__ == "__main__":
    main()
