"""Compare full and fast prefill at fixed continuation prefixes. Output is JSON Lines."""

import argparse
import json
import math
import subprocess
import sys

import linked_records
import workloads


def fixture(size, modes):
    seed, records = {"80K": (8721, 3930), "256K": (9393, 12912), "1M": (114, 51000)}[size]
    assignments, _, lockers = linked_records.directory(seed)
    questions = []
    for i in range(6):
        index = (2 * i + 1) * 128 // 12
        site = list(assignments)[index]
        three = [lockers[(index + j) % 128] for j in (0, 81, 39)]
        for kind, ids in (("linked", [site]), ("triple", three)):
            prompt = linked_records.request("", kind, ids)["messages"][0]["content"]
            questions.append((f"{kind}{i}", prompt))
    for name, _, prompt in workloads.CASES:
        questions.append((name, "\nEnd of records. Answer this independent question. " + prompt))
    return {
        "capacity": 1048576 if size == "1M" else 262144,
        "text": linked_records.ledger(seed, records),
        "tasks": questions,
        "modes": ["full", *modes],
    }


def summarize(result):
    tasks = result["tasks"]
    total = sum(t["steps"] for t in tasks)
    hits = sum(t["matches"] for t in tasks)
    assert total > 0 and all(0 <= t["matches"] <= t["steps"] <= 65 for t in tasks)
    if result["mode"] == "full":
        assert all(t["kl"] == t["tv"] == 0 for t in tasks) and hits == total
    for key in ("kl", "tv", "nll", "max_kl"):
        assert all(math.isfinite(t[key]) and t[key] >= -1e-7 for t in tasks)
    result["steps"] = total
    result["matches"] = hits
    for key in ("kl", "tv", "nll"):
        result[key] = sum(t["steps"] * t[key] for t in tasks) / total
    result["max_kl"] = max(t["max_kl"] for t in tasks)
    print(
        f"{result['mode']} at {result['prefix']:,} positions. Greedy agreement {hits}/{total} "
        f"({hits / total:.2%}), mean KL {result['kl']:.5f} nats, TV {result['tv']:.5f}.",
        file=sys.stderr,
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--executable", default="build/glimmer-precision")
    ap.add_argument("--size", choices=("80K", "256K", "1M"), default="80K")
    ap.add_argument("--modes", nargs="+", choices=("fast", "sparse", "joint"), default=["fast"])
    args = ap.parse_args()
    data = fixture(args.size, list(dict.fromkeys(args.modes)))
    out = subprocess.run(
        [args.executable], input=json.dumps(data) + "\n", text=True, stdout=subprocess.PIPE, check=True
    )
    outputs = [json.loads(line) for line in out.stdout.splitlines()]
    assert [r["mode"] for r in outputs] == data["modes"]
    assert all([t["name"] for t in r["tasks"]] == [name for name, _ in data["tasks"]] for r in outputs)
    assert len({r["prefix"] for r in outputs}) == 1
    for result in outputs:
        assert [t["steps"] for t in result["tasks"]] == [t["steps"] for t in outputs[0]["tasks"]]
        summarize(result)
