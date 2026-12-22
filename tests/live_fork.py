"""A new branch can wait for prefill, then use a prompt between committed decode steps."""

import argparse
import http.client
import json
from concurrent.futures import ThreadPoolExecutor

from api import call, chat, server
from parallel import CHAT, until


def active(port):
    return until(port, lambda s: s["active"] == 1 and not s["waiting"])


def read(port, key, text):
    body = chat(
        text,
        user="lab",
        prompt_cache_key=key,
        draft="off",
        max_tokens=4096,
        stream=True,
        direct=True,
    )
    stream = call(port, CHAT, body, stream=True)
    until(
        port,
        lambda s: (
            not s["decoding"]
            and any(r["active"] and r["cached_tokens"] >= 2048 for r in s["slots"])
        ),
    )
    return stream


def cancel_branch(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", CHAT, json.dumps(payload), {"Content-Type": "application/json"})
        assert until(port, lambda s: s["waiting_for_source"] == 1)["active"] == 1
    finally:
        conn.close()
    assert active(port)["totals"]["incomplete"] == 1


def exercise(port, workers):
    task = "Write 500 separate Python functions, each with its own example. Keep going."
    base = "The weekly inventory is up to date.\n" * 3800
    text = base + task

    def ask(key, prompt=text, **kw):
        return chat(
            prompt,
            user="lab",
            prompt_cache_key=key,
            prompt_cache_source="review",
            direct=True,
            max_tokens=48,
            **kw,
        )

    stream = read(port, "review", text)
    try:
        cancel_branch(port, ask("cancelled"))
        waiting = workers.submit(call, port, CHAT, ask("first"))
        assert until(port, lambda s: s["waiting"] == 1)["active"] == 1
        # A later turn without a source hint must queue behind its own
        # branch, even though the destination slot has not been created.
        follow_up = ask("first")
        del follow_up["prompt_cache_source"]
        following = workers.submit(call, port, CHAT, follow_up)
        status = until(port, lambda s: s["waiting"] == 2 or s["active"] > 1 or following.done())
        assert status["waiting"] == 2 and status["active"] == 1
        assert status["waiting_for_source"] == 1
        # Neither another user's hint nor a small unrelated request is a barrier.
        isolated = dict(ask("first", "Say Italy."), user="isolated")
        foreign = call(port, CHAT, isolated)
        assert foreign["timings"]["forked_tokens"] == 0
        assert not waiting.done() and not following.done()
        first = waiting.result(timeout=25)
        prompt = first["usage"]["prompt_tokens"]
        assert prompt > 26215 and first["timings"]["forked_tokens"] == prompt
        assert first["timings"]["live_fork"]
        assert first["timings"]["queue_ms"] > 0
        repeat = following.result(timeout=8)
        assert repeat["choices"] == first["choices"]
        assert repeat["usage"]["prompt_tokens_details"]["cached_tokens"] == prompt
        assert not repeat["timings"]["forked_tokens"]
        assert repeat["timings"]["queue_ms"] > 0
        assert active(port)["decoding"] == 1

        # Vary the new question and enter during active target-only decode.
        question = base + "Write a SQL table definition for inventory."
        edited = call(port, CHAT, ask("second", question))
        assert prompt - 128 < edited["timings"]["forked_tokens"] < prompt
        assert edited["timings"]["live_fork"]
        replay = call(port, CHAT, ask("third"))
        assert replay["timings"]["forked_tokens"] == prompt
        assert replay["choices"] == first["choices"]
        state = active(port)
        assert state["decoding"] == 1 and state["shared_kv_bytes"] > 0
        # The owner can be cancelled without invalidating any live branch.
    finally:
        stream.close()
    state = until(port, lambda s: not s["queued"])
    assert state["totals"]["incomplete"] == 2 and not state["reserved_kv_bytes"]
    for name, content, expected in [("second", question, edited), ("third", text, replay)]:
        repeat = call(port, CHAT, ask(name, content))
        assert repeat["choices"] == expected["choices"]
        assert not repeat["timings"]["forked_tokens"]
        assert (
            repeat["usage"]["prompt_tokens_details"]["cached_tokens"]
            == repeat["usage"]["prompt_tokens"]
        )
    call(port, "/api/engine", {"action": "clear"})
    control = call(port, CHAT, ask("solo", question, draft="off"))
    assert control["choices"] == edited["choices"]
    assert not control["usage"]["prompt_tokens_details"]["cached_tokens"]

    # A source that fails to finish its first prompt cannot lend any
    # uncommitted rows. Closing it releases its pending branch immediately.
    call(port, "/api/engine", {"action": "clear"})
    stream = read(port, "review", text)
    try:
        waiting = workers.submit(call, port, CHAT, ask("orphan", "Reply only Rome."))
        until(port, lambda s: s["waiting"] == 1)
    finally:
        stream.close()
    reply = waiting.result(timeout=8)
    assert not reply["timings"]["forked_tokens"] and reply["timings"]["queue_ms"] > 0
    assert until(port, lambda s: not s["queued"])["totals"]["incomplete"] == 3
    print("Active forks, separate users, client disconnects and editing during decode passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    args = parser.parse_args()
    with (
        server(
            "--context", "64K", "--fast-prefill", "--ram-slots", "0", executable=args.executable
        ) as port,
        ThreadPoolExecutor(max_workers=2) as workers,
    ):
        exercise(port, workers)
