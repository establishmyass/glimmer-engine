"""Check agent_loop.py and coding_session.py logs and report streamed tool latency."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def digest(event):
    if "text" in event:
        return hashlib.sha256(event["text"].encode()).hexdigest()
    value = event["sha256"]
    if len(bytes.fromhex(value)) != 32:
        raise ValueError("Invalid answer hash")
    return value


def signatures(meta, rows):
    additions = meta["additions"] if "additions" in meta else [None] * meta["turns"]
    if not rows or len(rows) != 2 * len(additions):
        raise ValueError("Incomplete tool loop")
    expected = []
    for i, size in enumerate(additions):
        request, reply = rows[2 * i : 2 * i + 2]
        if not (
            request["phase"] == "request"
            and request["finish"] == "tool_calls"
            and len(request["tools"]) == 1
            and request["tools"][0]["name"] == "read_file"
            and reply["phase"] == "result"
            and reply["finish"] == "stop"
            and digest(reply) != hashlib.sha256(b"").hexdigest()
            and (size is None or abs(reply["file_tokens"] - size) < 64)
        ):
            raise ValueError(f"Unexpected tool turn {i + 1}")
        for event in (request, reply):
            if event["new"] != event["prompt"] - event["cached"] or event["new"] < 0:
                raise ValueError("Invalid prefix length")
            expected.append(
                (
                    event["prompt"],
                    event["finish"],
                    event["generated"],
                    event["reasoning"],
                    digest(event),
                    event["tools"],
                )
            )
    return expected


def report(path):
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    expected = signatures(meta, rows)
    print(f"### {path.name}\n")
    print("| Turn | Prompt | Wait for tool | File tokens | Newly processed | Wait for text |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    hits = []
    for i, (request, reply) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        if i:
            hits.append(request["tool_ms"])
        print(
            f"| {i + 1} | {request['prompt']:,} | {request['tool_ms'] / 1000:.3f} s |"
            f" {reply['file_tokens']:,} | {reply['new']:,} | {reply['first_text_ms'] / 1000:.3f} s |"
        )
    total = sum(row["elapsed_ms"] for row in rows)
    print(f"\nThe {len(rows)} requests took {total / 1000:.2f} s in total.")
    generated = sum(row["generated"] for row in rows)
    seconds = sum(row["timings"]["decode_ms"] for row in rows) / 1000
    fraction = sum(row["cached"] for row in rows) / sum(row["prompt"] for row in rows)
    if seconds > 0:
        rate = (generated - len(rows)) / seconds
        print(
            f"Generated {generated:,} tokens at {rate:.1f} decode tok/s with {fraction:.1%} prompt reuse."
        )
    if hits:
        print(f"The median wait for a subsequent tool call was {statistics.median(hits):.0f} ms.")
    print()
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--compare", action="store_true", help="Require identical results across logs."
    )
    args = parser.parse_args()
    reference = None
    for path in args.paths:
        got = report(path)
        if args.compare and reference is not None and reference != got:
            raise ValueError(f"{path} differs from {args.paths[0]}")
        reference = got
