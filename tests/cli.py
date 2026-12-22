"""Check terminal requests, failure recovery and optional model handling."""

import json
import subprocess
import tempfile
from pathlib import Path

EXE = "build/glimmer"
COMMON = ["--quiet", "--json", "--date", "2026-12-19", "--temperature", "0", "--direct", "-n", "96"]


def invoke(*args, stdin="", error=None):
    p = subprocess.run(
        [EXE, *args], input=stdin, capture_output=True, text=True, timeout=90, check=False
    )
    if error:
        assert p.returncode != 0 and error.lower() in p.stderr.lower(), (p.stderr, p.stdout)
        return p.stderr
    p.check_returncode()
    return [json.loads(line) for line in p.stdout.splitlines()]


def test(directory):
    for invalid in ("0", "0K", "K", "-32K", "1.5M", "1025K", "2M", "32KB", "2147483648K"):
        invoke("tokenize", "--context", invalid, error="context must be")
    invoke("serve", "--batch", "2049", "--start-unloaded", error="prompt batch must")
    invoke("serve", "--draft", "always", "--start-unloaded", error="expected --draft")
    invoke("serve", "--idle-timeout", "-1", "--start-unloaded", error="nonnegative")
    invoke("serve", "--host", "999.0.0.1", "--start-unloaded", error="IPv4 address")
    for option, value in (
        ("--parallel", "0"),
        ("--parallel", "5"),
        ("--queue", "-1"),
        ("--ram-slots", "9"),
    ):
        invoke("serve", option, value, "--start-unloaded", error=option)
    invoke("ask", "--bad-flag", error="unknown option")
    assert invoke("tokenize", stdin="The capital of France is") == [[954, 7963, 323, 11698, 373]]
    print("Options and CPU-only tokenization passed.", flush=True)
    # A partial assistant must not prevent the target model from serving.
    broken = directory / "partial assistant"
    broken.mkdir()
    (broken / "model.safetensors").write_bytes(b"")
    text = directory / "test note.txt"
    text.write_text("The special label for drawer 5 is QUARTZ.\n")
    q = "What is the capital of France? Answer with the city name only."
    requests = [
        "/effort bad",
        "/file " + str(text),
        "What is the special label for drawer 5? Only the label.",
        "/reset",
        "Describe a tree. " * 500,
        q,
        "/quit",
    ]
    rows = invoke(
        "chat",
        *COMMON,
        "--draft-model",
        str(broken),
        "--context",
        "1k",
        stdin="\n".join(requests) + "\n",
    )
    assert (
        len(rows) == 2 and "QUARTZ" in rows[0]["content"].upper() and "Paris" in rows[1]["content"]
    ), rows
    assert all(row["timings"]["draft_blocks"] == 0 for row in rows)
    print(
        "File attachment, reset, failed request recovery and optional draft fallback passed.",
        flush=True,
    )
    raw = {"prompt": [200000, 954, 7963, 323, 11698, 373], "max_tokens": 1, "temperature": 0}
    payload = directory / "request.json"
    payload.write_text(json.dumps(raw))
    rows = invoke(
        "request", "--file", str(payload), "--quiet", "--json", "--no-graph", "--batch", "3"
    )
    assert rows[0]["content"] == " Paris"
    answer = invoke("ask", *COMMON, "--no-graph", "--batch", "7", "--draft", "off", stdin=q)
    assert answer[0]["content"].strip(".\n ") == "Paris"
    assert answer[0]["finish_reason"] == "stop"
    print("Raw and chat requests, stdin, eager execution and small batches passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
