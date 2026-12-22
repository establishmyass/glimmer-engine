"""Time a multi-turn coding harness over Chat Completions on a generated repository.

All files are fixtures created in memory. The tool handler checks the exact
expected function and path. No generated code runs and no local file is opened.
"""

import argparse
import hashlib
import json
import random
import sys
import time

from api import call, server

READ = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the full contents of a text file in the repository.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Repository-relative path"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

LABELS = ("apricot", "juniper", "cobalt", "orchid", "walnut", "garnet", "saffron", "hickory")


def fixture(port, size, turn, *, variant=0):
    """Build deterministic Python source within one short line of a token target."""
    rng = random.Random(9173 + turn + 257 * variant)
    lines = []
    prefix = "# Service registry generated for the test repository.\nENDPOINTS = {\n"
    suffix = "}\n"
    name = f"service_{turn:02d}"
    for i in range(size // 14 + 100):
        color = rng.choice(("amber", "ocean", "cedar", "snow", "pearl"))
        lines.append(f'    "{name}_{i:06d}": ("{color}", {rng.randrange(1024, 65536)}),\n')

    def materialize(n):
        body = prefix + "".join(lines[:n]) + suffix
        if turn:
            body += f'RUN_LABEL = "{LABELS[turn - 1]}"\n'
        return body

    n = size // 19
    for _ in range(5):
        body = materialize(n)
        total = call(port, "/api/tokenize", {"content": body, "return_tokens": False})["count"]
        if abs(size - total) <= 32:
            return body, total
        n = round(n * size / total)
    raise ValueError(f"Could not create a {size}-token fixture")


def print_record(row):
    print(json.dumps(row), flush=True)


def inference(port, payload, step, reference, *, compact=False, record=print_record):
    started = time.perf_counter()

    def elapsed():
        return 1000 * (time.perf_counter() - started)

    response = call(port, "/v1/chat/completions", payload, timeout=7200, stream=True)
    text = ""
    calls = []
    stats = finish = first = tool_ms = None
    previous = None
    gaps = []
    for line in response:
        if not line.strip() or line.startswith(b":"):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line.removeprefix(b"data: "))
        if "error" in event:
            raise RuntimeError(event["error"])
        if not event["choices"]:
            stats = event
            continue
        choice = event["choices"][0]
        delta = choice["delta"]
        finish = choice.get("finish_reason") or finish
        if piece := delta.get("content"):
            now = elapsed()
            first = first or now
            if previous is not None:
                gaps.append(now - previous)
            previous = now
            text += piece
        for item in delta.get("tool_calls", []):
            tool_ms = elapsed()
            calls.append({k: v for k, v in item.items() if k != "index"})

    duration = elapsed()
    assert stats and finish
    usage, timing = stats["usage"], stats["timings"]
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    result = {
        "phase": step,
        "file_tokens": reference,
        "prompt": prompt,
        "cached": cached,
        "new": prompt - cached,
        "generated": usage["completion_tokens"],
        "reasoning": usage["completion_tokens_details"]["reasoning_tokens"],
        "first_text_ms": first,
        "gap_p95_ms": sorted(gaps)[(95 * len(gaps) + 99) // 100 - 1] if gaps else 0,
        "gap_max_ms": max(gaps, default=0),
        "tool_ms": tool_ms,
        "elapsed_ms": duration,
        "text": text,
        "tools": [item["function"] for item in calls],
        "finish": finish,
        "timings": timing,
    }
    if compact:
        summary = {k: v for k, v in result.items() if k != "text"}
        summary["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        record(summary)
    else:
        record(result)
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = calls
    payload["messages"].append(msg)
    return result, calls


def benchmark(port, args):
    code, base = fixture(port, args.prefix, 0)
    messages = [
        {
            "role": "system",
            "content": "You are a build engineer. Use read_file exactly once for each requested file. "
            "Read the exact path provided by the user. Answer using only the value in the file.",
        }
    ]
    payload = {
        "model": "glimmer",
        "messages": messages,
        "tools": [READ],
        "tool_choice": "auto",
        "temperature": 0,
        "reasoning_effort": args.effort,
        "current_date": "2026-12-21",
        "max_tokens": 1024,
        "stream": True,
        "stream_options": {"include_usage": True},
        "draft": args.draft,
        "seed": 501,
    }
    config = call(port, "/api/status")
    print(
        json.dumps(
            {
                "context": config["context"],
                "sparse": config["sparse_prefill"],
                "fast": config.get("fast_prefill", False),
                "prefix": base,
                "additions": args.additions,
                "effort": args.effort,
                "draft": args.draft,
            }
        ),
        flush=True,
    )
    history = 0
    for turn, wanted in enumerate(args.additions, 1):
        path = f"registry/shard_{turn}.py"
        body = f"Use read_file to inspect {path}. Return only the RUN_LABEL string, without quotes."
        if turn == 1:
            body = "The base registry is below.\n" + code + "\nEnd of base registry.\n" + body
        messages.append({"role": "user", "content": body})
        action, calls = inference(port, payload, "request", base if turn == 1 else 0)
        assert action["finish"] == "tool_calls" and len(calls) == 1, action
        tool = calls[0]
        assert tool["function"]["name"] == "read_file"
        assert json.loads(tool["function"]["arguments"]) == {"path": path}, tool
        if turn == 1:
            assert not action["cached"]
        else:
            assert action["cached"] >= history - 8, "Previous turn was discarded"
        content, tokens = fixture(port, wanted, turn)
        messages.append({"role": "tool", "tool_call_id": tool["id"], "content": content})
        result, more = inference(port, payload, "result", tokens)
        assert not more and result["finish"] == "stop"
        assert result["text"].strip(" .\"'\r\n" + chr(96)).lower() == LABELS[turn - 1], result[
            "text"
        ]
        assert result["cached"] >= action["prompt"] - 8, "Prefix lost at tool return"
        history = result["prompt"]
        print(
            f"Turn {turn} verified at {history:,} tokens. "
            f"Tool in {action['tool_ms']:.0f} ms, answer in {result['first_text_ms']:.0f} ms",
            file=sys.stderr,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", choices=("256K", "1M"), default="256K")
    parser.add_argument("--prefix", type=int, default=200000)
    parser.add_argument("--additions", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    parser.add_argument("--sparse-prefill", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="low")
    parser.add_argument("--draft", choices=("auto", "off", "on"), default="auto")
    args = parser.parse_args()
    capacity = 262144 if args.context == "256K" else 1048576
    if len(args.additions) > len(LABELS) or min(args.prefix, *args.additions) < 256:
        parser.error("Use at most eight tool results and at least 256 tokens per file")
    if args.prefix + sum(args.additions) + 2048 > capacity:
        parser.error("Allow at least 2,048 positions for questions and answers")
    opts = ["--sparse-prefill"] if args.sparse_prefill else []
    if args.fast_prefill:
        opts.append("--fast-prefill")
    with server("--context", args.context, *opts, executable=args.executable) as port:
        benchmark(port, args)


if __name__ == "__main__":
    main()
