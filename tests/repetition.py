"""Verify predictions from repeated output against the regular target sampler."""

import argparse
import hashlib
import json

from api import call, chat, server

TASKS = [
    (
        "numbered",
        (
            "Write a Python function that assigns 100 consecutive array elements one at a time. "
            "Write all 100 lines literally. Each line should look like result[0] = values[1], "
            "then result[1] = values[2], and so on. Do not use a loop or skip any lines."
        ),
    ),
    (
        "table",
        (
            "Output only CSV with two columns: row_id and status. "
            "Give sequential row numbers starting at 1 through 150. The status is pending on every row."
        ),
    ),
    (
        "edit",
        (
            "Print all numbers from 1 to 200, separated by commas and a space. "
            "Replace the number 51 by the word HELLO. Print nothing else."
        ),
    ),
    (
        "source",
        (
            "Write a Python function to parse a web server access log, including error checks. "
            "Show the complete function in a Markdown code block. Explain how each part works. "
            "Then include a second identical copy of the complete function for easy copying."
        ),
    ),
]


def run(port, baseline):
    total = 0
    for i, (name, question) in enumerate(TASKS):
        body = chat(
            question,
            direct=True,
            max_tokens=1536 if name == "source" else 512,
            seed=192,
            sampler="gumbel",
            temperature=0.4 if i == 2 else 0,
            frequency_penalty=0.03 if i else 0,
            top_k=64,
        )
        reference = None
        for mode in baseline + ["auto"]:
            out = call(port, "/v1/chat/completions", dict(body, draft=mode))
            answer = out["choices"]
            assert answer[0]["message"]["content"]
            if reference is None:
                reference = answer
            assert answer == reference, (name, mode)
            t = out["timings"]
            n = t["repeat_tokens"]
            total += n
            assert 0 <= n < out["usage"]["completion_tokens"]
            if mode != "auto":
                assert t["repeat_blocks"] == n == 0
            else:
                assert n > 0, (name, t)
            digest = hashlib.sha256(answer[0]["message"]["content"].encode()).hexdigest()
            row = dict(
                case=name,
                draft=mode,
                output=out["usage"]["completion_tokens"],
                sha256=digest,
                finish=answer[0]["finish_reason"],
                **t,
            )
            print(json.dumps(row), flush=True)
    assert total > 200, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--include-off", action="store_true")
    args = parser.parse_args()
    with server(executable=args.executable, reference=False) as port:
        run(port, ["off", "on"] if args.include_off else ["on"])
