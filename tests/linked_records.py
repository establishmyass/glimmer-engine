"""Measure single and linked lookups among 128 plausible distractors at long context."""

import argparse
import json
import random
import re
from collections import Counter

from api import call, chat, server
from records import answer

CAPACITY = {f"{n}K": 1024 * n for n in (32, 64, 128, 256, 512, 768)}
CAPACITY["1M"] = 1048576


def directory(seed):
    # Each namespace contains unique IDs. The two halves appear in independent order.
    rng = random.Random(seed)
    sites, lockers, seals = (rng.sample(range(a, a + 2999), 128) for a in (1000, 4000, 7000))
    assignments = dict(zip(sites, lockers, strict=True))
    labels = dict(zip(lockers, seals, strict=True))
    order = lockers.copy()
    rng.shuffle(order)
    return assignments, labels, order


def ledger(seed, records):
    assignments, labels, order = directory(seed)
    rng = random.Random(seed + 1)
    lines = [
        (
            "Office directory and maintenance ledger. A site has exactly one locker. "
            "Each locker has a unique four-digit seal number.\n"
        )
    ]
    notes = {}
    for i, (site, locker) in enumerate(assignments.items()):
        notes[(i + 1) * records // 260] = f"Assignment. Site {site} uses locker {locker}.\n"
    for i, locker in enumerate(order):
        notes[(i + 131) * records // 260] = f"Label. Locker {locker} has seal {labels[locker]}.\n"
    for i in range(records):
        if i in notes:
            lines.append(notes[i])
        item = rng.choice(("valve", "hose", "tank", "sensor", "switch", "gate", "cable", "pump"))
        action = rng.choice(("checked", "replaced", "tested", "removed", "installed"))
        lines.append(
            f"Inspection {i + 1:06d}. The {item} at station {rng.randrange(100):02d} was {action}. "
            f"Room temperature {rng.randrange(10, 50)} degrees.\n"
        )
    return "".join(lines)


def request(text, kind, ids):
    if kind == "single":
        question = f"What is the seal number on locker {ids[0]}?"
    elif kind == "linked":
        question = f"Which locker is assigned to site {ids[0]}, and what is its seal number?"
    else:
        question = (
            f"What are the seal numbers for lockers {ids[0]}, {ids[1]} and {ids[2]} in that order?"
        )
    return chat(
        f"{text}\nEnd of ledger. {question} Answer with just the numbers in order, separated by spaces.",
        direct=True,
        max_tokens=48,
        seed=203,
        return_tokens=False,
    )


def sized_ledger(port, target, seed):
    records = max(400, (target - 4800) // 21)
    for _ in range(6):
        text = ledger(seed, records)
        tokens = call(port, "/api/tokenize", request(text, "single", [4112]))["count"]
        if target - 900 <= tokens <= target - 128:
            return text, tokens
        records += round((target - 512 - tokens) / 21)
    raise ValueError("Could not size the prompt")


def run(port, target, seed, count, decode_log=None):
    config = call(port, "/api/status")
    assert config["context"] == target
    text, tokens = sized_ledger(port, target, seed)
    print(
        json.dumps(
            {
                "seed": seed,
                "capacity": target,
                "tokens": tokens,
                "sparse_prefill": config["sparse_prefill"],
                "fast_prefill": config.get("fast_prefill", False),
            }
        ),
        flush=True,
    )
    assignments, labels, order = directory(seed)
    hits, exact = Counter(), Counter()
    total = Counter()
    for i in range(count):
        # Spread questions across each half. Multiple IDs are intentionally out of order.
        depth = (2 * i + 1) * len(order) // (2 * count)
        site = list(assignments)[depth]
        box = assignments[site]
        three = [order[(depth + shift) % len(order)] for shift in (0, 81, 39)]
        for kind, ids, wanted in (
            ("single", [order[depth]], [labels[order[depth]]]),
            ("linked", [site], [box, labels[box]]),
            ("triple", three, [labels[j] for j in three]),
        ):
            found, first, reply = answer(port, request(text, kind, ids))
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert (
                (tokens - 80 <= cached < reply["usage"]["prompt_tokens"]) if total else cached == 0
            )
            numbers = [int(x) for x in re.findall(r"\d+", found)]
            # Report strict formatting separately. Some answers repeat the
            # question ID before an otherwise correct list of numbers.
            matched = numbers == wanted or numbers == ids + wanted
            formatted = found == " ".join(map(str, wanted))
            exact[kind] += int(formatted)
            hits[kind] += int(matched)
            total[kind] += 1
            timing = reply["timings"]
            assert bool(timing.get("fast_prefill_tokens")) == config.get("fast_prefill", False)
            assert bool(timing["sparse_prefill_tokens"]) == (
                config["sparse_prefill"] and target > 32768
            )
            print(
                json.dumps(
                    {
                        "task": kind,
                        "ids": ids,
                        "expected": wanted,
                        "answer": found,
                        "match": matched,
                        "exact": formatted,
                        "prompt": reply["usage"]["prompt_tokens"],
                        "prompt_ms": timing["prompt_ms"],
                        "prefill_tps": timing["prompt_tokens_per_second"],
                        "sparse": timing["sparse_prefill_tokens"],
                        "fast": timing.get("fast_prefill_tokens", 0),
                        "generated": reply["usage"]["completion_tokens"],
                        "cached": cached,
                        "first_ms": first,
                    }
                ),
                flush=True,
            )
    print(json.dumps({"correct": hits, "exact": exact, "queries": total}), flush=True)
    if decode_log:
        from workloads import pairs

        if target - tokens < 480:
            raise ValueError("Choose a ledger with at least 480 free tokens for decode benchmarks")
        with open(decode_log, "x", encoding="utf-8") as output:
            pairs(
                port,
                text,
                tokens,
                tokens,
                config.get("fast_prefill", False),
                output,
                config["sparse_prefill"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", choices=CAPACITY, default="256K")
    parser.add_argument("--sparse-prefill", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument(
        "--decode-log", help="Also measure eight paired streaming workloads on this cached ledger"
    )
    parser.add_argument("--seed", type=int, default=479)
    parser.add_argument("--count", type=int, default=12, choices=range(1, 129), metavar="1..128")
    args = parser.parse_args()
    capacity = CAPACITY[args.context]
    options = ("--sparse-prefill",) if args.sparse_prefill else ()
    if args.fast_prefill:
        options += ("--fast-prefill",)
    with server("--context", args.context, *options) as api:
        run(api, capacity, args.seed, args.count, args.decode_log)
