"""Benchmark complete visible replies. Compare verified drafting to single-token decoding."""

import argparse
import ast
import json
import re
import statistics

from api import call, chat, server


def code_reply(answer):
    block = re.search(r"\x60\x60\x60(?:python|py)?\s*(.*?)\x60\x60\x60", answer, re.DOTALL)
    tree = ast.parse(block[1].strip() if block else answer.strip())
    assert any(isinstance(node, ast.FunctionDef) and node.name == "lower_bound" for node in tree.body)


def explanation(answer):
    assert "shadow" in answer.lower() and "sun" in answer.lower() and len(answer.split()) > 45


def test(port, rounds, modes):
    tasks = [
        (
            "Python",
            (
                "Write a Python function lower_bound(values, target) using binary search. "
                "Include a docstring and three assert statements. Return just one Python code block."
            ),
            code_reply,
            0,
        ),
        (
            "Explanation",
            (
                "In about 120 words, explain how sunlight causes a tree's shadow to "
                "move during the day. Write for a curious ten-year-old."
            ),
            explanation,
            0.7,
        ),
    ]
    results = []
    for name, prompt, check, temp in tasks:
        outputs = []
        for mode in modes:
            payload = chat(prompt, draft=mode, temperature=temp, direct=True, seed=203, max_tokens=512)
            runs = []
            # One full warm-up per mode. Clear the prefix for every measured prompt.
            for i in range(rounds + 1):
                call(port, "/api/engine", {"action": "clear"})
                reply = call(port, "/v1/chat/completions", payload)
                result = reply["choices"][0]
                text = result["message"]["content"]
                assert result["finish_reason"] == "stop", result
                assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                check(text)
                outputs.append(text)
                assert outputs[0] == text, f"Unstable output for {name} with draft={mode}"
                if i:
                    runs.append(reply["timings"])
            item = {
                "name": name,
                "draft": mode,
                "tokens": reply["usage"]["completion_tokens"],
                **{
                    key: statistics.median(r[key] for r in runs)
                    for key in ("tokens_per_second", "prompt_ms", "total_ms", "tokens_per_block")
                },
            }
            print(
                f"{name:12} {mode:4} {item['tokens']:3} tokens, {item['tokens_per_second']:6.1f} tok/s, "
                f"{item['total_ms']:6.1f} ms total, {item['tokens_per_block']:.2f} tok/block",
                flush=True,
            )
            results.append(item)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=["on", "auto", "off"], default=["auto", "off"])
    parser.add_argument("--json", action="store_true", help="also print the full results as JSON")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("at least one timed round is required")
    with server() as port:
        data = test(port, args.rounds, args.modes)
    if args.json:
        print(json.dumps(data, indent=2))
