"""Compare verified ATEM tool proposals with normal target sampling on the HTTP API."""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from agent_loop import READ, fixture
from api import call, server

STATUS = {
    "type": "function",
    "function": {
        "name": "get_status",
        "description": "Report current build status.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search_library",
        "description": "Find titles in the local library catalogue.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query", "limit"],
            "additionalProperties": False,
        },
    },
}


def compare_calls(baseline, actual):
    # Each response has its own transport ID. Compare all sampled fields,
    # including the raw function arguments and ordering of multiple calls.
    seen = set()
    for response in (baseline, actual):
        for choice in response["choices"]:
            for tool in choice["message"].get("tool_calls", []):
                ident = tool.pop("id")
                assert ident.startswith("call_") and ident not in seen
                seen.add(ident)
    assert baseline["choices"] == actual["choices"], (baseline["choices"], actual["choices"])
    assert baseline["usage"]["completion_tokens"] == actual["usage"]["completion_tokens"]
    assert (
        baseline["usage"]["completion_tokens_details"]
        == actual["usage"]["completion_tokens_details"]
    )


def compare(port, prefix):
    root, size = fixture(port, prefix, 0)
    system = "Act as a build engineer. Use the requested tool once. The repository starts here.\n"
    cases = [
        ("Read src/config.py using read_file.", "read_file", {"path": "src/config.py"}),
        ("Call get_status to fetch the current build state.", "get_status", {}),
        ("Read src/worker.cc, ignoring src/old.cc.", "read_file", {"path": "src/worker.cc"}),
    ]
    proposed, long_match = 0, 0
    for i, (task, expected, args) in enumerate(cases):
        body = {
            "messages": [
                {"role": "system", "content": system + root + "\nEnd of repository."},
                {"role": "user", "content": task},
            ],
            "tools": [READ, STATUS],
            "model": "glimmer",
            "max_tokens": 384,
            "reasoning_effort": "low",
            "current_date": "2026-12-21",
            "temperature": 0,
            "seed": 69,
        }
        path = "/v1/chat/completions"
        baseline = call(port, path, dict(body, draft="off"), timeout=1800)
        actual = call(port, path, dict(body, draft="auto"))
        compare_calls(baseline, actual)
        assert actual["usage"]["prompt_tokens_details"]["cached_tokens"] >= size
        choice = actual["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        (tool,) = choice["message"]["tool_calls"]
        fn = tool["function"]
        assert fn["name"] == expected and json.loads(fn["arguments"]) == args, fn
        t = actual["timings"]
        assert 0 <= t["tool_draft_blocks"] <= t["draft_blocks"]
        assert 0 <= t["tool_draft_tokens"] <= actual["usage"]["completion_tokens"]
        assert not baseline["timings"]["tool_draft_blocks"]
        if i == 2:
            assert t["tool_draft_blocks"] == 0
        proposed += t["tool_draft_blocks"]
        long_match = max(long_match, t["tool_draft_tokens"])
        print(
            expected,
            t["tool_draft_blocks"],
            "proposals,",
            t["tool_draft_tokens"],
            "verified tokens",
        )
    assert proposed >= 1 and long_match > 16
    # A sampled answer must use the same random draws when guessing
    # the argument as when it generates one token at a time.
    body.update(temperature=0.65, sampler="gumbel", seed=71, presence_penalty=0.1)
    body["messages"][-1]["content"] = cases[0][0]
    for top_k in (1, 64, 0):
        body["top_k"] = top_k
        baseline = call(port, path, dict(body, draft="off"))
        actual = call(port, path, dict(body, draft="auto"))
        compare_calls(baseline, actual)
    print("Matched direct generation for greedy, sampled and full-logit calls. No tools executed.")


def parallel_tools(port):
    path = "/v1/chat/completions"
    labels = ["bluebirds", "tin mines", "nebulae", "solar panels"]
    barrier = threading.Barrier(len(labels), timeout=10)

    def make_request(i, label):
        return {
            "model": "glimmer",
            "tools": [SEARCH, STATUS],
            "messages": [
                {
                    "role": "user",
                    "content": f'Call search_library once with query "{label}" and limit {i + 2}.',
                }
            ],
            "prompt_cache_key": f"library-{i}",
            "max_tokens": 256,
            "reasoning_effort": "low",
            "temperature": 0,
            "current_date": "2026-12-21",
        }

    bodies = [make_request(i, label) for i, label in enumerate(labels)]
    direct = [call(port, path, dict(body, draft="off")) for body in bodies]

    def client(body):
        barrier.wait()
        return call(port, path, dict(body, draft="auto"))

    with ThreadPoolExecutor(max_workers=len(labels)) as clients:
        replies = list(clients.map(client, bodies))
    for i, (ref, reply) in enumerate(zip(direct, replies)):
        compare_calls(ref, reply)
        (tool,) = reply["choices"][0]["message"]["tool_calls"]
        fn = tool["function"]
        assert fn["name"] == "search_library", fn
        assert json.loads(fn["arguments"]) == {"query": labels[i], "limit": i + 2}, fn
        assert reply["timings"]["batched_steps"], reply
    assert sum(t["timings"]["tool_draft_tokens"] for t in replies) >= 16
    print("Four concurrent tool calls matched the individual names, strings and numeric arguments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--prefix", type=int, default=65000)
    args = parser.parse_args()
    with server("--fast-prefill", executable=args.executable) as port:
        compare(port, args.prefix)
        parallel_tools(port)
