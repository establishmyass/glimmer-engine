"""Run real multi-turn and retrieval tests with the compiled engine, no Python ML packages."""

import json
import subprocess


def run_chat(extra=()):
    records = " ".join(
        f"Log entry {i:03d}. Batch {i % 5} has passed routine inspection." for i in range(420)
    )
    messages = [
        "What is the capital of France? Answer with the city name only.",
        "What is the river flowing through the city we just discussed? Only its name, no articles.",
        "/reset",
        "The secret word is marigold. Remember that word. Here are some records. "
        + records
        + " What was the secret word at the start? Reply with just the word.",
        "What color is a typical flower of that name? One word.",
        "/reset",
        "Return the result of 123 times 27 as an integer, no other text.",
        "/quit",
    ]
    p = subprocess.run(
        [
            "build/glimmer",
            "chat",
            "--effort",
            "low",
            "--temperature",
            "0",
            "--date",
            "2026-12-19",
            "-n",
            "256",
            "--json",
            "--quiet",
            *extra,
        ],
        input="\n".join(messages) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    rows = [json.loads(x) for x in p.stdout.splitlines()]
    assert len(rows) == 5, (p.stdout, p.stderr)
    for row in rows:
        print(
            repr(row["content"][:100]),
            row["usage"]["prompt_tokens"],
            row["usage"]["prompt_tokens_details"],
            round(row["timings"]["tokens_per_second"], 1),
            row["finish_reason"],
            flush=True,
        )
    assert rows[0]["content"].strip(". \n").casefold() == "paris"
    assert "seine" in rows[1]["content"].lower()
    assert rows[2]["usage"]["prompt_tokens"] > 4096
    assert rows[2]["content"].strip(". \n").casefold() == "marigold"
    assert rows[3]["usage"]["prompt_tokens_details"]["cached_tokens"] > 4096
    assert "3321" in rows[4]["content"].replace(",", "")
    assert all(r["finish_reason"] == "stop" for r in rows)


if __name__ == "__main__":
    run_chat()
