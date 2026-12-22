"""Probe recall at several positions in one long, nonuniform equipment log."""

import argparse
import json
import random
import sys
import time

from api import call, chat, server

# Slot in percent of the log, depot, and independent answer. None of these
# names or words are used as filler. Questions are asked in a different order.
CARDS = (
    (1, "Sunrise", "marigold"),
    (24, "Horizon", "cedar"),
    (49, "Orchard", "walnut"),
    (75, "Harbor", "violet"),
    (98, "Summit", "granite"),
)


def corpus(n):
    rng = random.Random(317)
    lines = ["Read the inspection records and calibration cards in this maintenance log.\n"]
    cards = {n * slot // 100: (name, word) for slot, name, word in CARDS}
    for i in range(n):
        if i in cards:
            name, word = cards[i]
            lines.append(f"Calibration card for {name} depot. Its assigned code word is {word}.\n")
        item = rng.choice(("valve", "sensor", "hose", "pump", "switch", "tank", "gauge", "cable"))
        action = rng.choice(("replaced", "cleaned", "checked", "installed", "adjusted"))
        lines.append(
            f"Record {i + 1:06d}. Site {rng.randrange(100):02d}, rack {rng.randrange(100):02d}. "
            f"The {item} was {action}. Temperature {rng.randrange(10, 90)} degrees.\n"
        )
    return "".join(lines)


def request(text, name):
    return chat(
        f"{text}\nEnd of records. What is the assigned code word on the calibration card for {name} depot? "
        "Respond with just the code word.",
        direct=True,
        seed=203,
        max_tokens=48,
        return_tokens=False,
    )


def answer(port, data):
    start = time.perf_counter()
    stream = call(
        port,
        "/v1/chat/completions",
        dict(data, stream=True, glimmer_events=True, stream_options={"include_usage": True}),
        stream=True,
        timeout=7200,
    )
    progress, content, first, final = 0, "", None, None
    for line in stream:
        if not line.strip() or line.startswith(b":"):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line.removeprefix(b"data: "))
        assert "error" not in event, event
        if "glimmer" in event:
            stage = event["glimmer"]
            if stage["stage"] == "prompt" and stage["current"] >= progress + 65536:
                progress = stage["current"]
                status = call(port, "/api/status")
                free = status.get("vram_free", 0) // 1048576
                print(
                    f"{progress:,} / {stage['total']:,} in {time.perf_counter() - start:.1f} s, "
                    f"{free:,} MiB free",
                    file=sys.stderr,
                    flush=True,
                )
        elif event.get("choices"):
            content += event["choices"][0]["delta"].get("content", "")
            if content and first is None:
                first = 1000 * (time.perf_counter() - start)
        elif event.get("usage"):
            final = event
    else:
        raise ValueError("Interrupted response")
    assert final and first is not None
    return content.strip(), first, final


def measure(port, target, edit):
    def count(text):
        return call(port, "/api/tokenize", request(text, CARDS[2][1]))["count"]

    records = max(100, int(1000 * (target - 512) / count(corpus(1000))))
    for _ in range(5):
        text = corpus(records)
        tokens = count(text)
        if target - 1024 <= tokens <= target - 64:
            break
        records = int(records * (target - 512) / tokens)
    else:
        raise ValueError("Could not size the prompt")
    config = call(port, "/api/status")
    sparse = config["sparse_prefill"]
    fast = config["fast_prefill"]
    print(
        json.dumps(
            {
                "records": records,
                "tokens": tokens,
                "capacity": target,
                "sparse_prefill": sparse,
                "fast_prefill": fast,
            }
        ),
        flush=True,
    )
    correct = 0
    for sequence, index in enumerate((2, 0, 4, 1, 3)):
        depth, name, want = CARDS[index]
        begin = time.perf_counter()
        data = request(text, name)
        found, first, reply = answer(port, data)
        elapsed = time.perf_counter() - begin
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        match = found.strip(" .\r\n").casefold() == want
        correct += int(match)
        print(
            json.dumps(
                {
                    "depth_pct": depth,
                    "expected": want,
                    "answer": found,
                    "match": match,
                    "prompt": usage["prompt_tokens"],
                    "cached": cached,
                    "sparse": reply["timings"]["sparse_prefill_tokens"],
                    "fast": reply["timings"]["fast_prefill_tokens"],
                    "generated": usage["completion_tokens"],
                    "first_text_ms": reply["timings"]["first_text_ms"],
                    "client_first_ms": first,
                    "prompt_ms": reply["timings"]["prompt_ms"],
                    "prefill_tps": reply["timings"]["prompt_tokens_per_second"],
                    "elapsed_s": elapsed,
                }
            ),
            flush=True,
        )
        assert (tokens - 48 <= cached < usage["prompt_tokens"]) if sequence else cached == 0
        assert bool(reply["timings"]["sparse_prefill_tokens"]) == (sparse and tokens >= 43008)
        assert bool(reply["timings"]["fast_prefill_tokens"]) == (fast and tokens >= 26624)
    print(json.dumps({"correct": correct, "queries": len(CARDS)}), flush=True)
    if edit:
        # Change a record well before the retained sliding window. This
        # tests a different cache boundary from editing the final question.
        _, depot, old = CARDS[4 if target > 32768 else 3]
        before = call(port, "/api/status")["checkpoint_bytes"]
        revised = text.replace(f"code word is {old}.", "code word is willow.")
        assert revised != text
        start = time.perf_counter()
        found, first, result = answer(port, request(revised, depot))
        elapsed = time.perf_counter() - start
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(
            json.dumps(
                {
                    "edited": depot,
                    "expected": "willow",
                    "answer": found,
                    "checkpoints_mib": before // 1048576,
                    "cached": cached,
                    "client_first_ms": first,
                    "elapsed_s": elapsed,
                }
            ),
            flush=True,
        )
        assert found.strip(" .\r\n").casefold() == "willow"
        assert 0 < before <= 1248 * 1048576 and 0 < cached <= tokens - 2048 and cached % 8192 == 0
        cleared = call(port, "/api/engine", {"action": "clear"})
        assert cleared["cached_tokens"] == cleared["checkpoint_bytes"] == 0
    assert correct == len(CARDS), "One or more code words were not recalled"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-prefill", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument("--context", choices=["32K", "256K", "1M"], default="256K")
    parser.add_argument(
        "--edit", action="store_true", help="Also change one card and check prefix recovery"
    )
    args = parser.parse_args()
    target = {"32K": 32768, "256K": 262144, "1M": 1048576}[args.context]
    options = () if args.context == "256K" else ("--context", str(target))
    if args.sparse_prefill:
        options += ("--sparse-prefill",)
    if args.fast_prefill:
        options += ("--fast-prefill",)
    with server(*options) as port:
        assert call(port, "/api/status")["sparse_prefill"] == args.sparse_prefill
        assert call(port, "/api/status")["context"] == target
        measure(port, target, args.edit)
