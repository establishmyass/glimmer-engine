"""Verify and summarize results from tests/records.py and tests/linked_records.py."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

TASKS = ("single", "linked", "triple")


def load(path):
    with path.open(encoding="utf-8") as stream:
        info, *rows = (json.loads(line) for line in stream)

    def check(value, message):
        if not value:
            raise ValueError(f"{path} {message}")

    n = info["tokens"]
    capacity = info["capacity"]
    sparse = info["sparse_prefill"]
    fast = info.get("fast_prefill", False)
    ledger = "seed" in info
    edit = rows.pop() if rows and "edited" in rows[-1] else None
    check(len(rows) > 1 and "queries" in rows[-1], "incomplete run")
    summary = rows.pop()
    check(capacity - 1024 <= n < capacity, "unexpected input size")
    check(isinstance(sparse, bool) and isinstance(fast, bool), "missing prefill method")
    first, *rest = rows
    check(first["prompt"] == n and first["cached"] == 0, "expected a fresh prompt")
    check(all(n - 80 <= row["cached"] < row["prompt"] for row in rest), "unexpected reuse")
    hits, total, exact = Counter(), Counter(), Counter()
    questions = []
    for row in rows:
        prompt, new = row["prompt"], row["prompt"] - row["cached"]
        check(0 < row["generated"] <= 48 and prompt + row["generated"] <= capacity, "bad token count")
        # These fixtures have one large user message ending just short of
        # capacity. Older sparse runs ended on a checkpoint boundary.
        end = (prompt - 2048) // 2048 * 2048
        check(row.get("fast", 0) == (max(0, end - 16384) if fast else 0), "wrong fast range")
        selected = {max(0, end - 32768) if sparse else 0}
        if sparse and not fast:
            selected.add(max(0, end // 8192 * 8192 - 32768))
        check(row["sparse"] in selected, "wrong sparse range")
        ms = row["prompt_ms"]
        check(0 < ms < 7200000, "invalid time")
        check(math.isclose(new * 1000 / ms, row["prefill_tps"], rel_tol=1e-6), "inconsistent rate")
        first_ms = row["first_ms" if ledger else "client_first_ms"]
        check(ms <= first_ms < 7200000, "invalid first content time")
        expected, answer = row["expected"], row["answer"]
        if ledger:
            kind = row["task"]
            check(kind in TASKS, "unknown task")
            values = [int(num) for num in re.findall(r"\d+", answer)]
            matched = values == expected or values == row["ids"] + expected
            formatted = answer == " ".join(map(str, expected))
            check(formatted == row["exact"], "wrong exact match flag")
            exact[kind] += int(formatted)
            questions.append((kind, row["ids"], expected))
        else:
            kind = "card"
            matched = answer.strip(" .\r\n").casefold() == expected
            questions.append((row["depth_pct"], expected))
        check(matched == row["match"], "wrong retrieval flag")
        hits[kind] += int(matched)
        total[kind] += 1

    if ledger:
        check(all(total[k] == total["single"] > 0 for k in TASKS), "unbalanced ledger tasks")
        check(
            summary == {"correct": dict(hits), "exact": dict(exact), "queries": dict(total)}, "bad tally"
        )
        check(edit is None, "unexpected edit")
    else:
        check(sorted(depth for depth, _ in questions) == [1, 24, 49, 75, 98], "missing card")
        check(summary == {"correct": hits["card"], "queries": 5}, "bad tally")
    if edit:
        check(edit["answer"].strip(" .\r\n").casefold() == edit["expected"] == "willow", "wrong edit")
        check(0 < edit["cached"] <= n - 2048 and not edit["cached"] % 8192, "wrong rewind boundary")
        check(0 < edit["checkpoints_mib"] <= 1248, "wrong checkpoint size")

    key = (ledger, n, info.get("seed", 0))
    mode = (sparse, fast)
    name = ("Sparse + fast" if fast else "Sparse") if sparse else ("Fast" if fast else "Full")
    data = [f"{n:,}", name, f"{first['prefill_tps']:,.0f}"]
    if ledger:
        data += [str(info["seed"])]
        data += [f"{hits[k]}/{total[k]}" for k in TASKS]
        data += [f"{sum(v.values())}/{len(rows)}" for v in (hits, exact)]
    else:
        cached_ms = median(row["client_first_ms"] for row in rest)
        data += [f"{first['client_first_ms'] / 1000:.2f}", f"{cached_ms:.1f}", f"{hits['card']}/5"]
        data += [f"{edit['cached']:,}", f"{edit['elapsed_s']:.2f}"] if edit else ["—", "—"]
    return key, mode, questions, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--paired", action="store_true", help="require a full run and a comparison")
    args = parser.parse_args()
    grouped = {}
    for path in args.results:
        key, mode, questions, cells = load(path)
        pair = grouped.setdefault(key, {})
        if mode in pair:
            parser.error(f"{path} duplicates another run")
        pair[mode] = questions, cells
    previous = None
    for key, pair in sorted(grouped.items()):
        if args.paired and (len(pair) < 2 or (False, False) not in pair):
            parser.error(f"missing comparison at {key}")
        if any(row[0] != next(iter(pair.values()))[0] for row in pair.values()):
            parser.error(f"different questions or expected answers at {key}")
        if previous != key[0]:
            print()
            if key[0]:
                print("| Tokens | Prefill | tok/s | Seed | Single | Linked | Triple | Numbers | Exact |")
            else:
                print(
                    "| Tokens | Prefill | tok/s | First text (s) | Follow-up (ms) | Cards | Reused after edit | Edit (s) |"
                )
            print("| ---: | :--- |" + " ---: |" * (len(next(iter(pair.values()))[1]) - 2))
            previous = key[0]
        for _, (_, cells) in sorted(pair.items()):
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
