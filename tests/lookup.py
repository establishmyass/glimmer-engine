"""Compare verified prompt reuse with DFlash-2 alone and sequential generation."""

import argparse
import json
import statistics

from api import call, chat, server


def run(port, rounds):
    source = (
        "from dataclasses import dataclass\n\n@dataclass\nclass Customer:\n"
        "    name: str\n    country: str\n    active: bool = True\n\n\n"
        "def active_customers(customers: list[Customer]) -> list[Customer]:\n"
        "    return [customer for customer in customers if customer.active]\n\n"
    )
    for i in range(12):
        source += (
            f"def get_customer_{i}() -> Customer:\n"
            f"    return Customer(name='Example {i}', country='Scotland', active=True)\n\n"
        )
    for label, prompt in [
        ("copy", "Print this text verbatim, including line breaks, in a single code block.\n" + source),
        (
            "docstring",
            (
                "Add a docstring to active_customers and leave the rest unchanged. "
                f"Return all the updated code in a single code block.\n```python\n{source}```"
            ),
        ),
        (
            "replace",
            (
                "Replace the word Scotland with Ireland in this code. Return the ENTIRE updated file, "
                f"retaining all other lines unchanged. No explanation.\n```python\n{source}```"
            ),
        ),
    ]:
        reference = None
        for mode in ("off", "on", "auto"):
            timings = []
            payload = chat(prompt, temperature=0, direct=True, max_tokens=512, seed=203, draft=mode)
            for i in range(1 if mode == "off" else rounds + 1):
                call(port, "/api/engine", {"action": "clear"})
                reply = call(port, "/v1/chat/completions", payload)
                answer = reply["choices"][0]
                assert answer["finish_reason"] == "stop"
                content = answer["message"]["content"]
                assert "active_customers" in content and "get_customer_11" in content
                if label == "replace":
                    assert "Ireland" in content and "Scotland" not in content
                if reference is None:
                    reference = answer
                assert reference == answer, (label, mode, content)
                usage, metrics = reply["usage"], reply["timings"]
                assert not usage["prompt_tokens_details"]["cached_tokens"]
                assert 0 <= metrics["lookup_blocks"] <= metrics["draft_blocks"]
                assert 0 <= metrics["lookup_tokens"] <= usage["completion_tokens"] - 1
                if mode != "auto":
                    assert metrics["lookup_blocks"] == 0
                elif label != "replace":
                    assert metrics["lookup_tokens"] > 128, metrics
                if i or mode == "off":
                    timings.append(metrics["tokens_per_second"])
            print(
                f"{label:10} {mode:4} {usage['completion_tokens']} tokens, "
                f"{metrics['lookup_tokens']} from lookup blocks, "
                f"{statistics.median(timings):.1f} tokens/s",
                flush=True,
            )


def long_edit(port, rounds):
    """Time copying unchanged spans on both sides of a single edit, with penalties."""
    records = [
        {
            "sensor": f"weather-{1000 + i}",
            "zone": ["north", "south", "east", "west"][i % 4],
            "interval": (i * 253) % 59 + 1,
            "enabled": i % 7 != 3,
        }
        for i in range(80)
    ]
    source = "[\n  " + ",\n  ".join(json.dumps(item) for item in records) + "\n]"
    records[38]["interval"] = 89
    req = chat(
        "Return this entire JSON array with the interval for weather-1038 changed to 89. "
        "Keep one object per line. Preserve all other fields and formatting. Output only JSON.\n"
        + source,
        direct=True,
        temperature=0,
        frequency_penalty=0.001,
        max_tokens=4096,
    )
    compare_edit(port, rounds, "JSON edit", req, records, 1000)


def rename(port, rounds):
    """Changing the length of the repeated name shifts all later source positions."""
    records = [
        {
            "sensor": f"station-{100 + i}",
            "region": "Ireland",
            "duration": i + 4,
            "enabled": bool(i % 3),
        }
        for i in range(29)
    ]
    source = "[\n  " + ",\n  ".join(json.dumps(item) for item in records) + "\n]"
    req = chat(
        "Replace all occurrences of Ireland with New South Wales in the JSON below. "
        "Preserve the original indentation and all other fields. Return only JSON, one object per line.\n"
        + source,
        direct=True,
        max_tokens=1380,
        seed=203,
    )
    for row in records:
        row["region"] = "New South Wales"
    compare_edit(port, rounds, "Rename", req, records, 500)


def compare_edit(port, rounds, label, req, records, minimum):
    original = None
    for mode in ("off", "auto"):
        times = []
        for i in range(1 if mode == "off" else rounds + 1):
            call(port, "/api/engine", {"action": "clear"})
            res = call(port, "/v1/chat/completions", dict(req, draft=mode), timeout=240)
            choice = res["choices"][0]
            assert choice["finish_reason"] == "stop"
            output = choice["message"]["content"].strip()
            assert json.loads(output.removeprefix("```json").removesuffix("```")) == records
            if original is None:
                original = choice
            assert original == choice, "Verified copy changed output"
            metrics = res["timings"]
            if mode == "auto":
                assert metrics["lookup_tokens"] > minimum
            else:
                assert metrics["lookup_tokens"] == 0
            assert not res["usage"]["prompt_tokens_details"]["cached_tokens"]
            if i or mode == "off":
                times.append(metrics["tokens_per_second"])
        print(
            f"{label:10} {mode:4} {res['usage']['completion_tokens']} tokens, "
            f"{metrics['lookup_tokens']} from lookup blocks, "
            f"{statistics.median(times):.1f} tokens/s",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--long", action="store_true", help="Also test two longer JSON edits")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use at least one timed round")
    with server() as port:
        run(port, args.rounds)
        if args.long:
            long_edit(port, args.rounds)
            rename(port, args.rounds)
