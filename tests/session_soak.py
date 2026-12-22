"""Exercise a long-lived server with eight changing conversations and an interrupted ninth."""

import argparse
import hashlib
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from api import call, chat, server
from latency import measure
from parallel import CHAT, until
from responses import stream
from serving import documents, edited

CLIENTS = 8
STEPS = 8
MIB = 1 << 20


def signature(result):
    return tuple(
        result[key]
        for key in (
            "sha256",
            "finish",
            "prompt_tokens",
            "output_tokens",
            "reasoning_tokens",
        )
    )


def as_response(port, request):
    body = dict(request)
    messages = body.pop("messages")
    body["input"] = messages[0]["content"] if len(messages) == 1 else messages
    body["max_output_tokens"] = body.pop("max_tokens")
    body["reasoning"] = {"effort": body.pop("reasoning_effort")}
    body.pop("stream_options")
    reply, events = stream(port, **body)
    text = "".join(
        e["delta"] for e in events if e["type"] == "response.output_text.delta"
    )
    content = "".join(
        part["text"]
        for item in reply["output"]
        if item["type"] == "message"
        for part in item["content"]
    )
    assert content == text and text
    usage = reply["usage"]
    return {
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "finish": "stop" if reply["status"] == "completed" else "length",
        "prompt_tokens": usage["input_tokens"],
        "cached": usage["input_tokens_details"]["cached_tokens"],
        "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["output_tokens_details"]["reasoning_tokens"],
    }


def disconnect(port, barrier):
    # Keep one of the nine places available for intermittent cancellation.
    # Disconnect after visible generation starts, not at the stream headers.
    payload = chat(
        "Write a long Python implementation of a binary tree with a complete test suite.",
        prompt_cache_key="interrupted",
        direct=True,
        stream=True,
        draft="off",
        max_tokens=1024,
    )
    barrier.wait()
    with call(port, CHAT, payload, stream=True) as response:
        for line in response:
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                assert "error" not in event
                if any(
                    choice["delta"].get("content")
                    for choice in event.get("choices", [])
                ):
                    return
    raise AssertionError("Stream ended before interruption")


def controls(port, separate):
    lengths = [n * 1024 for n in (12, 16, 20, 24, 28, 32, 48, 64)]
    samples = documents(port, 0, CLIENTS, 64, "auto", lengths=lengths)
    # Two tenants share the same key names. Each key sees three versions
    # of a file. Obtain each expected answer from sequential target sampling.
    for i, (_, body) in enumerate(samples):
        body.update(
            user=f"tenant-{i // 4}",
            prompt_cache_key=f"source-{i % 4}",
            seed=2026 + i,
            max_tokens=32 + 16 * (i % 4),
        )
    clients = []
    for versions in zip(samples, edited(samples, 1), edited(samples, 2), strict=True):
        prompts = []
        for _, payload in versions:
            if separate:
                # Keep the document byte-for-byte stable in its own user
                # turn. The template inserts a boundary before the question.
                message = payload["messages"][0]
                document, marker, question = message["content"].partition(
                    "\nEnd of inspection records. Independent question.\n"
                )
                assert marker and document and question
                payload = dict(
                    payload,
                    messages=[
                        dict(message, content=document + marker),
                        dict(message, content=question),
                    ],
                )
            baseline = measure(port, dict(payload, draft="off"))
            prompts.append((payload, signature(baseline)))
        clients.append(prompts)
    cleared = call(port, "/api/engine", {"action": "clear"})
    assert not cleared["largest_cached_tokens"]
    return clients, cleared


def run(port, pool, clients, cycle):
    gate = threading.Barrier(CLIENTS + 1, timeout=20)

    def worker(i):
        rng = random.Random(cycle * CLIENTS + i)
        variants = [0, 0, 1, 1, 2, 2, rng.randrange(3), rng.randrange(3)]
        rng.shuffle(variants)
        gate.wait()
        output = []
        for step, version in enumerate(variants):
            payload, expected = clients[i][version]
            # Switch APIs without changing the session or sampling configuration.
            send = as_response if (i + step) % 2 else measure
            result = send(port, payload)
            assert signature(result) == expected, (
                cycle,
                i,
                step,
                expected,
                signature(result),
            )
            output.append(result)
        return output

    partial = pool.submit(disconnect, port, gate)
    rows = [row for group in pool.map(worker, range(CLIENTS)) for row in group]
    partial.result()
    assert len(rows) == CLIENTS * STEPS
    return rows


def exercise(port, cycles, separate):
    clients, start = controls(port, separate)
    previous = start["totals"]
    with ThreadPoolExecutor(max_workers=CLIENTS + 1) as pool:
        for cycle in range(1, cycles + 1):
            rows = run(port, pool, clients, cycle)
            state = until(port, lambda s: not s["queued"])
            assert state["peak_active"] == 4 and state["peak_batch"] >= 2
            assert not state["reserved_kv_bytes"] and not state["memory_waiting"]
            assert not state["ready_steps"] and not state["shared_kv_bytes"]
            assert state["session_restores"] > start["session_restores"]
            totals = state["totals"]
            changes = {
                k: totals[k] - previous[k]
                for k in totals
                if k != "tokens_per_busy_second"
            }
            assert changes["completed"] == len(rows) and changes["incomplete"] == 1
            assert not changes["queue_full"]
            for key, field in [
                ("prompt_tokens", "prompt_tokens"),
                ("cached_tokens", "cached"),
                ("completion_tokens", "output_tokens"),
                ("reasoning_tokens", "reasoning_tokens"),
            ]:
                assert changes[key] == sum(row[field] for row in rows), (key, changes)
            previous = totals
            info = Path(f"/proc/{state['pid']}/status").read_text().splitlines()
            rss = next(
                int(line.split()[1]) // 1024
                for line in info
                if line.startswith("VmRSS:")
            )
            print(
                json.dumps(
                    {
                        "cycle": cycle,
                        "verified": len(rows),
                        "changes": changes,
                        "vram_free_mib": state["vram_free"] // MIB,
                        "rss_mib": rss,
                        "kv_mib": state["physical_kv_bytes"] // MIB,
                        "parked_mib": state["parked_bytes"] // MIB,
                        "restores": state["session_restores"]
                        - start["session_restores"],
                        "evictions": state["session_evictions"]
                        - start["session_evictions"],
                    }
                ),
                flush=True,
            )
    final = call(port, "/api/engine", {"action": "clear"})
    for key in (
        "largest_cached_tokens",
        "reserved_kv_bytes",
        "parked_bytes",
        "checkpoint_bytes",
        "host_window_bytes",
        "shared_kv_bytes",
    ):
        assert not final[key], (key, final[key])
    print(
        f"Verified {cycles * CLIENTS * STEPS} replies, {cycles} interrupted streams and final cache release.",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cycles", type=int, default=2, help="64 completions and one cancellation each"
    )
    parser.add_argument(
        "--separate-question",
        action="store_true",
        help="Use one user message for the document and another for the changing question.",
    )
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Use at least one cycle")
    with server(reference=False) as port:
        exercise(port, args.cycles, args.separate_question)


if __name__ == "__main__":
    main()
