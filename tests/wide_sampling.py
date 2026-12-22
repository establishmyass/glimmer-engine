"""Measure wide top-k and unrestricted sampling on one warm coding request."""

import argparse
import json

from api import server
from latency import measure
from serving import documents


def run(port, length, rounds):
    _, sample = documents(port, length, 1, 256, "auto")[0]
    measure(port, dict(sample, max_tokens=12))
    expected = {}
    for j in range(rounds):
        for k in (64, 257, 1024, 0):
            for method, penalty in (("cdf", 0), ("gumbel", 0), ("gumbel", 0.07)):
                body = dict(
                    sample,
                    top_k=k,
                    temperature=0.75,
                    top_p=0.95,
                    sampler=method,
                    frequency_penalty=penalty,
                )
                result = measure(port, body)
                assert result["cached"] == result["prompt_tokens"]
                key = (k, method, penalty)
                signature = (result["sha256"], result["output_tokens"], result["finish"])
                assert expected.setdefault(key, signature) == signature
                row = {"k": k, "method": method, "penalty": penalty, "j": j, **result}
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    with server("--fast-prefill", executable=args.executable) as port:
        run(port, args.length, args.rounds)
