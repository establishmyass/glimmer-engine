"""Run Glimmer Turbo's pinned nine public prompts on this local HTTP engine.

Supply bench.py and llama-kv-cache.cpp as data. No third-party code is executed.
See docs/context.md for revisions and commands.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from api import call, server


def prompts(directory):
    def read(name, expected):
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected version of {name}")
        return data.decode("utf-8")

    script = read("bench.py", "487747b77e02ec0738a3b8059b4689fd8a4f34aa3dca4348ae4011ec36bb4dde")
    source = read(
        "llama-kv-cache.cpp", "dccd25e5831c14c8b025f97eab078a1b558f4a74af1b8de1701fab93d74ecce9"
    )
    variables = {
        node.targets[0].id: node.value
        for node in ast.parse(script).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }

    def expand(node):
        if isinstance(node, ast.Lambda):
            return expand(node.body)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return expand(node.left) + expand(node.right)
        if isinstance(node, ast.Name) and node.id == "CODE":
            return ast.literal_eval(variables["CODE"])
        if isinstance(node, ast.Call) and node.func.id == "source":
            name, size = map(ast.literal_eval, node.args)
            assert name == "src/llama-kv-cache.cpp" and size == 90000
            return source[:size]
        return ast.literal_eval(node)

    data = variables["PROMPTS"]
    return {k.value: expand(v) for k, v in zip(data.keys, data.values, strict=True)}


def run(directory, executable, draft, direct):
    cases = prompts(directory)
    assert len(cases) == 9
    with server("--context", "262144", executable=executable) as port:

        def ask(text, seed, limit=700):
            request = {
                "messages": [{"role": "user", "content": text}],
                "max_tokens": limit,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "seed": seed,
                "current_date": "2026-12-21",
                "draft": draft,
                "direct": direct,
            }
            return call(port, "/v1/chat/completions", request, timeout=300)

        ask("Say hello.", 0, 30)
        for task, prompt in cases.items():
            for seed in (1, 2, 3):
                reply = ask(prompt, seed)
                choice = reply["choices"][0]
                usage = reply["usage"]
                digest = hashlib.sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest()
                row = {
                    "task": task,
                    "seed": seed,
                    "draft": draft,
                    "direct": direct,
                    "finish": choice["finish_reason"],
                    "sha256": digest,
                    "visible": bool(choice["message"].get("content")),
                    "input": usage["prompt_tokens"],
                    "cached": usage["prompt_tokens_details"]["cached_tokens"],
                    "output": usage["completion_tokens"],
                    "reasoning": usage["completion_tokens_details"]["reasoning_tokens"],
                    "first_token_ms": reply["timings"].get("first_token_ms"),
                    "first_text_ms": reply["timings"].get("first_text_ms"),
                    "decode_ms": reply["timings"]["decode_ms"],
                }
                print(json.dumps(row), flush=True)


def compare(paths):
    runs = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        index = {(r["task"], r["seed"]): r for r in rows}
        names = list(dict.fromkeys(r["task"] for r in rows))
        assert len(names) == 9 and len(rows) == 27
        assert index.keys() == {(t, s) for t in names for s in (1, 2, 3)}
        assert all(1 < r["output"] <= 700 and 0 < r["decode_ms"] < 300000 for r in rows)
        if runs:
            for key, row in index.items():
                assert runs[0][key].get("direct", False) == row.get("direct", False)
                for field in ("input", "output", "reasoning", "finish", "sha256"):
                    assert runs[0][key][field] == row[field], (key, field)
        runs.append(index)
    print("| Task | Timed tokens | " + " | ".join(p.stem for p in paths) + " |")
    print("| :--- | ---: |" + " ---: |" * len(runs))
    for name in [*names, "All"]:
        keys = [k for k in index if k[0] == name or name == "All"]
        tokens = sum(index[k]["output"] - 1 for k in keys)
        rates = [tokens * 1000 / sum(batch[k]["decode_ms"] for k in keys) for batch in runs]
        print(f"| {name} | {tokens:,} | " + " | ".join(f"{rate:.1f}" for rate in rates) + " |")
    print(f"\nReplies with visible text {sum(r['visible'] for r in rows)}/27")
    print(f"Stopped within the limit {sum(r['finish'] == 'stop' for r in rows)}/27")
    print(f"Reasoning tokens {sum(r['reasoning'] for r in rows):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--draft", choices=["auto", "off"], default="auto")
    parser.add_argument("--direct", action="store_true", help="Use the direct-answer template")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--directory", type=Path)
    action.add_argument("--compare", type=Path, nargs="+")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        run(args.directory, args.executable, args.draft, args.direct)
