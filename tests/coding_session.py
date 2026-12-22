"""Measure a seeded coding session with streamed tools, reasoning and code.

Only in-memory fixtures are returned by read_file. No generated code is run.
This measures timing and protocol consistency, not the correctness of the code.
"""

import argparse
import json
import sys

from agent_loop import READ, fixture, inference, print_record
from api import call, server

TASKS = (
    (
        "by_region",
        1024,
        (
            "Group the endpoint names by region. Return a dictionary with sorted lists, "
            "including names that share a port. The input mapping must remain unchanged."
        ),
        "def by_region(endpoints):\n    return {r: [key] for key, (r, port) in endpoints.items()}",
    ),
    (
        "free_port",
        2048,
        (
            "Return the first unused port in an inclusive interval, considering every region. "
            "Raise ValueError for invalid limits or a full interval. Ports range from 1 through 65535."
        ),
        "def free_port(endpoints, low, high):\n    return max(p for _, p in endpoints.values()) + 1",
    ),
    (
        "merge_shards",
        4096,
        (
            "Merge any iterable of registry shards, keeping insertion order. Repeated identical "
            "entries are valid. Raise a descriptive ValueError when a name has a conflicting value."
        ),
        (
            "def merge_shards(shards):\n    merged = {}\n    for shard in shards:\n"
            "        merged.update(shard)\n    return merged"
        ),
    ),
    (
        "changes",
        1024,
        (
            "Compare two registries. Return a tuple of sorted name lists for added, removed and "
            "modified entries. A region change also counts as a modification."
        ),
        "def changes(old, new):\n    return list(new.keys() - old.keys()), [], []",
    ),
    (
        "dump_csv",
        2048,
        (
            "Return a CSV string sorted by service name with the header name,region,port. "
            "Handle quotes, embedded commas, newlines and non-ASCII text. Use LF record separators."
        ),
        (
            "def dump_csv(endpoints):\n    return ''.join(f'{s},{r},{p}\\n' "
            "for s, (r, p) in endpoints.items())"
        ),
    ),
    (
        "read_csv",
        2048,
        (
            "Read the CSV format from the previous task into a new registry. Reject missing columns, "
            "duplicate names and out-of-range ports. Include a round-trip test with dump_csv."
        ),
        "def read_csv(text):\n    return dict(line.split(',') for line in text.splitlines())",
    ),
)


def repository(port, prefix, client=0):
    """Materialize all tool results before timing a group of clients."""
    base, size = fixture(port, prefix, 0, variant=client)
    files = {}
    for index, (name, target, _, function) in enumerate(TASKS, 1):
        data = fixture(port, target, index, variant=client)[0] + "\n" + function + "\n"
        tokens = call(port, "/api/tokenize", {"content": data, "return_tokens": False})["count"]
        files[name] = (data, tokens)
    return base, size, files


def run(port, args, *, client=0, repo=None, record=print_record):
    base, size, files = repo or repository(port, args.prefix, client)
    history = [
        {
            "role": "system",
            "content": (
                "You maintain Python utilities for a service registry. Always use read_file "
                "once on the exact path in the current user request before answering. "
                "Work only on the current function. After reading, give a brief diagnosis, "
                "a complete replacement function and a small unittest suite with edge cases."
            ),
        }
    ]
    body = {
        "model": "glimmer",
        "prompt_cache_key": f"registry-coding-{client}" if client else "registry-coding-session",
        "tools": [READ],
        "messages": history,
        "temperature": args.temperature,
        "sampler": "gumbel",
        "reasoning_effort": args.effort,
        "current_date": "2026-12-21",
        "max_tokens": 3072,
        "stream": True,
        "stream_options": {"include_usage": True},
        "draft": args.draft,
    }
    record(
        {
            "prefix": size,
            "turns": len(TASKS),
            "effort": args.effort,
            "temperature": args.temperature,
            "draft": args.draft,
        }
    )
    previous = 0
    for index, (name, _, problem, _) in enumerate(TASKS, 1):
        path = f"registry/{name}.py"
        task = f"Read {path} with read_file, then fix {name}. {problem} Include the code and tests."
        if index == 1:
            task = "Here is an example registry.\n" + base + "\nEnd of registry.\n" + task
        history.append({"role": "user", "content": task})
        body["seed"] = 701 + index * 2 + client * 1000
        request, calls = inference(
            port, body, "request", size if index == 1 else 0, compact=True, record=record
        )
        assert request["finish"] == "tool_calls" and len(calls) == 1
        tool = calls[0]
        assert tool["function"]["name"] == "read_file"
        assert json.loads(tool["function"]["arguments"]) == {"path": path}
        data, tokens = files[name]
        history.append({"role": "tool", "tool_call_id": tool["id"], "content": data})
        body["seed"] += 1
        result, more = inference(port, body, "result", tokens, compact=True, record=record)
        assert not more and result["finish"] == "stop"
        assert f"def {name}(" in result["text"]
        if previous:
            assert request["cached"] >= previous - 8
        assert result["cached"] >= request["prompt"] - 8
        previous = result["prompt"]
        print(
            f"Client {client}, {name} at {previous:,} tokens, {result['generated']} generated",
            file=sys.stderr,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", default="build/glimmer")
    p.add_argument("--prefix", type=int, default=16384)
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="medium")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--draft", choices=["auto", "on", "off"], default="auto")
    args = p.parse_args()
    with server("--fast-prefill", executable=args.executable) as port:
        run(port, args)
