"""Adversarial scheduling and cache tests on temporary loopback servers."""

import argparse
import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, chat, server

CHAT = "/v1/chat/completions"
RAW = "/v1/completions"


def until(port, predicate, limit=15):
    started = time.monotonic()
    while True:
        status = call(port, "/health")
        if predicate(status):
            return status
        if time.monotonic() - started > limit:
            raise TimeoutError(status)
        time.sleep(0.02)


def disconnect_waiter(port, payload, metric):
    # A non-streaming client can close before the first HTTP response.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", CHAT, json.dumps(payload), {"Content-Type": "application/json"})
        state = until(port, lambda s: s[metric] == 1)
        assert state["queued"] == 2
    finally:
        conn.close()
    state = until(port, lambda s: s["queued"] == 1 and s[metric] == 0, limit=5)
    assert state["decoding"] == 1


def concurrent(port):
    config = call(port, "/health")
    assert config["parallel"] == 4 and config["paged_kv"] and config["fast_prefill"]
    assert config["kv_bytes"] == 156 * 2**20 and config["context"] == 1048576
    assert config["active"] == config["waiting"] == 0

    def request(i, width, k, mode):
        return chat(
            f"Project number {i}.\n"
            + "Computation of a geometric series. " * (20 + 41 * i)
            + "Give 100 numbered examples of series approximations, one per line.",
            direct=True,
            seed=1331 + i,
            sampler="gumbel" if i % 2 else "cdf",
            top_k=k,
            temperature=0.0 if k == 1 else 0.85,
            max_tokens=128,
            draft_nodes=width,
            draft=mode,
            frequency_penalty=0.05,
            presence_penalty=0.1,
            prompt_cache_key=f"tester-{i}",
        )

    cases = [
        request(i, *params)
        for i, params in enumerate([(4, 64, "on"), (8, 150, "on"), (16, 1, "on"), (0, 0, "off")])
    ]
    # Compare against individually sampled, single-token target passes.
    target = [call(port, CHAT, dict(payload, draft="off")) for payload in cases]
    assert all(not t["usage"]["prompt_tokens_details"]["cached_tokens"] for t in target)
    assert len({t["timings"]["slot"] for t in target}) == 4
    barrier = threading.Barrier(4, timeout=10)

    def run(params):
        barrier.wait()
        return call(port, CHAT, params)

    with ThreadPoolExecutor(max_workers=4) as executor:
        for round_no in range(2):
            replies = list(executor.map(run, cases))
            for expected, out in zip(target, replies):
                assert expected["choices"] == out["choices"], (expected, out)
                assert (
                    out["usage"]["prompt_tokens_details"]["cached_tokens"]
                    == out["usage"]["prompt_tokens"]
                )
                assert out["timings"]["batched_steps"] > 0, out["timings"]
                assert out["timings"]["slot"] == expected["timings"]["slot"]
            print(
                "Round",
                round_no + 1,
                "passed for mixed tree widths, penalties and full vocabulary.",
            )
    status = call(port, "/health")
    assert status["peak_active"] == 4 and status["batches"] and status["peak_batch"] >= 3, status
    assert status["batched_sequences"] >= 2 * status["batches"]
    assert status["draft_batches"] and status["batched_proposals"] >= 2 * status["draft_batches"]
    assert len(status["slots"]) == 4 and status["kv_bytes"] < 1500 * 2**20
    assert status["largest_cached_tokens"] == max(s["cached_tokens"] for s in status["slots"])
    assert "tester-" not in json.dumps(status)
    print("Coalesced", status["batched_sequences"], "steps into", status["batches"], "GPU passes.")
    changed = call(port, "/api/engine", {"action": "context", "context": 262144})
    assert changed["context"] == 262144
    for payload in cases:
        out = call(port, CHAT, dict(payload, max_tokens=1))
        assert (
            out["usage"]["prompt_tokens_details"]["cached_tokens"] == out["usage"]["prompt_tokens"]
        )
    reset = call(port, "/api/engine", {"action": "clear"})
    assert all(s["cached_tokens"] == 0 for s in reset["slots"])
    assert reset["largest_cached_tokens"] == 0
    assert reset["kv_bytes"] == 4 * 156 * 2**20
    print("Shrinking live slots retained fitting prefixes. Clear released their global pages.")


def anonymous_documents(port):
    call(port, "/api/engine", {"action": "clear"})
    docs = [
        chat(
            f"Registry {i}.\n"
            + "The equipment check completed successfully.\n" * 1800
            + "Return the registry number.",
            direct=True,
            max_tokens=4,
        )
        for i in range(5)
    ]

    def send(index, hit):
        row = call(port, CHAT, docs[index])
        usage = row["usage"]
        assert usage["prompt_tokens"] > 8192
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert (cached == usage["prompt_tokens"]) == hit
        return row["timings"]["slot"], row["choices"]

    first = [send(i, False) for i in range(4)]
    assert len({row[0] for row in first}) == 4
    for i in (1, 0, 2, 3):
        assert send(i, True) == first[i]
    assert send(4, False)[0] == first[1][0]
    assert send(0, True) == first[0]
    # Same routing prefix, different question. The cache still needs a
    # token-level match before it can reuse the final score.
    docs[0]["messages"][0]["content"] += " Reply in words."
    assert send(0, False)[0] == first[0][0]
    call(port, "/api/engine", {"action": "clear"})
    print("Alternating untagged documents, routing collisions and LRU replacement passed.")


def default_capacity(port):
    """Hold four streams open, fill the five waiting places and check overload."""
    status = call(port, "/health")
    assert (status["parallel"], status["queue_limit"]) == (4, 5)
    before = status["totals"]
    started = time.monotonic()
    long = chat(
        "Write 500 separate Python functions, each with its own example. Keep going.",
        draft="off",
        stream=True,
        direct=True,
        max_tokens=4096,
    )
    short = chat("What is the capital of Italy? One word.", direct=True, max_tokens=10)
    with ThreadPoolExecutor(max_workers=5) as clients:
        streams = []
        try:
            for i in range(4):
                payload = dict(long, prompt_cache_key=f"active-{i}")
                stream = call(port, CHAT, payload, stream=True)
                streams.append(stream)
                assert stream.readline().startswith(b"data: ")
            until(port, lambda s: s["decoding"] == 4)
            jobs = [
                clients.submit(call, port, CHAT, dict(short, prompt_cache_key=f"wait-{i}"))
                for i in range(5)
            ]
            full = until(port, lambda s: s["waiting"] == 5)
            assert full["active"] == 4 and full["queued"] == 9
            assert call(port, CHAT, dict(short, stream=True), expect=429)["error"]["code"] == 429
            assert not any(job.done() for job in jobs)
        finally:
            for stream in streams:
                stream.close()
        usages = []
        for job in jobs:
            reply = job.result(timeout=8)
            usages.append(reply["usage"])
            assert reply["timings"]["queue_ms"] > 0
            assert "Rome" in reply["choices"][0]["message"]["content"]
    after = until(port, lambda s: not s["queued"] and not s["reserved_kv_bytes"])["totals"]
    elapsed = 1000 * (time.monotonic() - started)
    assert 0 < after["busy_ms"] - before["busy_ms"] <= elapsed
    assert after["completed"] - before["completed"] == 5
    assert after["incomplete"] - before["incomplete"] == 4
    assert after["queue_full"] - before["queue_full"] == 1
    for kind in ["prompt_tokens", "completion_tokens"]:
        assert after[kind] - before[kind] == sum(usage[kind] for usage in usages)
    assert after["cached_tokens"] - before["cached_tokens"] == sum(
        usage["prompt_tokens_details"]["cached_tokens"] for usage in usages
    )
    assert after["reasoning_tokens"] - before["reasoning_tokens"] == sum(
        usage["completion_tokens_details"]["reasoning_tokens"] for usage in usages
    )
    expected_rate = 1000 * after["completion_tokens"] / after["busy_ms"]
    assert abs(after["tokens_per_busy_second"] - expected_rate) < 1e-6
    assert call(port, "/health")["totals"] == after
    print("Four active streams, five queued replies and HTTP 429 for request ten passed.")


def protocols(port):
    # A stable identifier should survive a client switching transport.
    # The header overrides a body hint. The user field separates clients.
    text = "Explain why the sky appears blue in exactly two sentences."
    payload = chat(text, direct=True, user="one", prompt_cache_key="paper", max_tokens=24)
    source = call(port, CHAT, payload)
    common = source["usage"]["prompt_tokens"]
    assert not source["usage"]["prompt_tokens_details"]["cached_tokens"]
    response = call(
        port,
        "/v1/responses",
        {
            "model": "glimmer",
            "user": "one",
            "prompt_cache_key": "different",
            "input": text,
            "direct": True,
            "current_date": payload["current_date"],
            "temperature": 0,
            "max_output_tokens": payload["max_tokens"],
            "reasoning": {"effort": "low"},
        },
        headers={"X-Glimmer-Session": "paper"},
    )
    assert response["usage"]["input_tokens_details"]["cached_tokens"] == common, response
    assert response["timings"]["slot"] == source["timings"]["slot"]
    other = call(port, CHAT, dict(payload, user="two"))
    assert other["timings"]["slot"] != source["timings"]["slot"]
    assert other["choices"] == source["choices"]
    assert not other["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert call(port, CHAT, payload)["timings"]["prompt_steps"] == 0
    call(port, "/api/engine", {"action": "clear"})
    print("Session header, Chat and Responses routing, and separate users passed.")


def overload(port):
    prompt = "Write a Python test suite with 500 different unit tests, one per function."
    long = chat(prompt, direct=True, max_tokens=8192, draft="off", stream=True)
    # One active, one waiting. A third must get HTTP 429 before streaming.
    first = call(port, CHAT, long, stream=True)
    first.readline()
    second = chat("What is the capital of France? City only.", direct=True)
    disconnect_waiter(port, second, "waiting")
    with ThreadPoolExecutor(max_workers=2) as clients:
        later = clients.submit(call, port, CHAT, second)
        s = until(port, lambda x: x["waiting"] == 1)
        assert s["active"] == 1 and s["queued"] == 2
        assert call(port, CHAT, long, expect=429)["error"]["code"] == 429
        first.close()
        reply = later.result(timeout=8)
        assert "Paris" in reply["choices"][0]["message"]["content"]
        assert reply["timings"]["queue_ms"] > 0
    until(port, lambda x: x["queued"] == 0)
    print("Overload, waiting and active cancellation passed.")


def memory_pressure(port):
    # Two million-token budgets exceed the free memory on a 24 GiB 4090.
    # Reserve a full window, but abort early to keep this test short.
    call(port, "/api/engine", {"action": "context", "context": 1048576})
    task = chat(
        "Write 500 separate functions, each with its own example in Python.",
        direct=True,
        draft="on",
        stream=True,
        max_tokens=1048576,
        prompt_cache_key="large",
    )
    running = call(port, CHAT, task, stream=True)
    assert running.readline().startswith(b"data: ")
    first = until(port, lambda s: s["decoding"] == 1)
    assert first["kv_bytes"] < 1400 * 2**20
    assert first["reserved_kv_bytes"] > 4000 * 2**20
    other = chat(
        "What is the capital of Italy? City only.",
        direct=True,
        draft="on",
        max_tokens=1048576,
        prompt_cache_key="other",
    )
    pressure = first.get("vram_free", 0) < first["reserved_kv_bytes"] + 4160 * 2**20
    if pressure:
        disconnect_waiter(port, other, "memory_waiting")
        print("A cancelled memory reservation released its slot.")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(call, port, CHAT, other)
        try:
            until(port, lambda s: s["active"] == 2)
            if pressure:
                state = until(port, lambda s: s["memory_waiting"] == 1)
                # A short third request fits on the test 4090 even with
                # the first output budget and second slot still live.
                if state["vram_free"] - state["reserved_kv_bytes"] >= 1280 * 2**20:
                    quick = dict(other, prompt_cache_key="small", max_tokens=12)
                    reply = pool.submit(call, port, CHAT, quick).result(timeout=8)
                    assert "Rome" in reply["choices"][0]["message"]["content"], reply
                    assert not pending.done()
                    print("A short request finished while a larger reservation was waiting.")
            time.sleep(0.25)
        finally:
            running.close()
        result = pending.result(timeout=15)
    assert "Rome" in result["choices"][0]["message"]["content"], result
    t = result["timings"]
    assert t["elapsed_ms"] >= t["queue_ms"] + t["setup_ms"] + t["decode_ms"]
    assert t["queue_ms"] >= t["memory_wait_ms"]
    if pressure:
        assert t["memory_wait_ms"] > 0, t
    final = until(port, lambda s: not s["queued"])
    assert final["kv_bytes"] < 1400 * 2**20 and final["reserved_kv_bytes"] == 0, final
    assert final["memory_waiting"] == 0
    print(f"Overlapping 1M budgets passed. GPU memory wait {t['memory_wait_ms']:.1f} ms.")


def window_replay(port):
    # A second client reserves most of the remaining VRAM. The other
    # client's 3,072-token answer outlives the 2,048-token rewind range.
    call(port, "/api/engine", {"action": "clear"})
    busy = chat(
        "Write all numbers from 1 to 5000 as comma separated integers, no shortcuts and no words. "
        "Start with 1,2,3 and keep going.",
        stream=True,
        direct=True,
        draft="off",
        max_tokens=1048576,
        prompt_cache_key="large",
    )
    payload = chat(
        "The inventory checks were completed without incident.\n"
        * 1100
        + "\nNow output only CSV with two columns: row_id and status. Give sequential row numbers "
        "starting at 1 through 2500. The status is pending on every row. Never skip numbers or "
        "abbreviate. Keep going until 2500.",
        direct=True,
        prompt_cache_key="basket",
        max_tokens=3072,
    )
    stream = call(port, CHAT, busy, stream=True)
    try:
        assert stream.readline().startswith(b"data: ")
        until(port, lambda s: s["decoding"] == 1)
        answer = call(port, CHAT, payload)
        tokens = answer["usage"]["prompt_tokens"]
        assert tokens >= 8192 and answer["usage"]["completion_tokens"] == 3072
        state = until(port, lambda s: s["active"] == 1)
        assert state["host_window_bytes"] in {0, 416 * 2**20}
    finally:
        stream.close()
    until(port, lambda s: not s["queued"])
    short = dict(payload, max_tokens=256)
    replay = call(port, CHAT, short)
    assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] == tokens
    assert replay["timings"]["prompt_steps"] == 0
    assert call(port, CHAT, dict(short, draft="off"))["choices"] == replay["choices"]
    assert call(port, "/api/engine", {"action": "clear"})["host_window_bytes"] == 0
    print(
        f"Recovered {tokens} tokens after 3072 generated, {state['host_window_bytes'] // 2**20} MiB in host RAM."
    )


def no_queue(port):
    # An occupied session can use up the queue even with free slots.
    task = chat(
        "Write 800 lines of C++.",
        direct=True,
        stream=True,
        max_tokens=16000,
        prompt_cache_key="same",
    )
    first = call(port, CHAT, task, stream=True)
    assert first.readline().startswith(b"data: ")
    assert call(port, CHAT, task, expect=429)["error"]["code"] == 429
    response = call(port, CHAT, chat("Answer 1+1.", direct=True, prompt_cache_key="second"))
    assert response["choices"][0]["message"]["content"]
    first.close()
    until(port, lambda s: not s["queued"])
    assert call(port, CHAT, dict(task, prompt_cache_key="x" * 257), expect=400)["error"]
    assert call(port, CHAT, dict(task, user={}), expect=400)["error"]
    print("Zero-length waiting queue and session identifier checks passed.")


def fairness(port):
    # Keep a prefill running while submitting a second request for the same
    # session and one for an unrelated chat. The free slot must serve the latter.
    large = chat(
        "Archive 1.\n" + "Here is a line of the inspection report.\n" * 6400 + "Say done.",
        direct=True,
        max_tokens=64,
        stream=True,
        prompt_cache_key="one",
    )
    long = call(port, CHAT, large, stream=True)
    assert long.readline().startswith(b"data: ")
    short = chat("What is the capital of Italy? One word.", direct=True, max_tokens=15)
    with ThreadPoolExecutor(max_workers=2) as pool:
        waiting = pool.submit(call, port, CHAT, dict(short, prompt_cache_key="one"))
        until(port, lambda x: x["waiting"] == 1)
        start = time.monotonic()
        result = call(port, CHAT, dict(short, prompt_cache_key="two"))
        elapsed = time.monotonic() - start
        assert "Rome" in result["choices"][0]["message"]["content"]
        assert not waiting.done() and call(port, "/health")["active"] > 0
        # An exclusive clear must wait for earlier requests.
        clear = pool.submit(call, port, "/api/engine", {"action": "clear"})
        until(port, lambda x: x["waiting"] >= 2)
        assert not clear.done()
        long.close()
        assert "Rome" in waiting.result(timeout=8)["choices"][0]["message"]["content"]
        assert clear.result(timeout=8)["cached_tokens"] == 0
    print(
        f"A short answer arrived during a long prompt in {elapsed:.3f} s. Control barrier passed."
    )


def parking(port):
    baseline = call(port, "/health")
    query = {"prompt": [317] * 9001, "temperature": 0, "max_tokens": 1}

    def send(key, expect_hit=False):
        r = call(port, RAW, query, {"X-Glimmer-Session": key})
        expected = len(query["prompt"]) if expect_hit else 0
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == expected, r
        if expect_hit:
            assert r["timings"]["ram_cache_tokens"] == expected
        return r["choices"]

    target = send("A")
    assert send("B") == target
    assert send("A", True) == target
    assert send("B", True) == target
    s = call(port, "/health")
    assert s["parked_sessions"] == 1 and s["parked_bytes"] > 0
    assert s["session_restores"] - baseline["session_restores"] == 2
    assert s["session_evictions"] - baseline["session_evictions"] == 3
    # A shrink warning must also cover a longer session parked in RAM.
    call(port, RAW, dict(query, prompt=[317] * 32), {"X-Glimmer-Session": "short"})
    occupied = call(port, "/health")
    assert occupied["cached_tokens"] == 32 and occupied["largest_cached_tokens"] == 9001
    cleared = call(port, "/api/engine", {"action": "clear"})
    assert cleared["parked_bytes"] == cleared["largest_cached_tokens"] == 0
    assert send("A") == target
    assert send("B") == target
    old = s["kv_bytes"]
    resized = call(port, "/api/engine", {"action": "context", "context": 4096})
    assert resized["parked_sessions"] == 0 and resized["kv_bytes"] < old
    assert call(port, "/api/engine", {"action": "unload"})["kv_bytes"] == 0
    print("Named session isolation, one-slot RAM swaps, clear, resize and unload passed.")


def shortened(port):
    # The original crosses the first 26,214-token page. The edited
    # request and its entire verification budget fit in the first page.
    full = [123 + i % 131 for i in range(27000)]
    short = full[:25950]

    def send(key, ids):
        body = {"prompt": ids, "prompt_cache_key": key, "temperature": 0, "max_tokens": 8}
        return call(port, RAW, body)

    send("A", full)
    send("B", [105] * 8500)
    resumed = send("A", short)
    assert resumed["timings"]["ram_cache_tokens"] == len(short) - 1
    status = call(port, "/health")
    assert status["kv_bytes"] == (156 + 104) * 2**20
    # An unrelated prompt for B should not pull the old B snapshot
    # back from RAM or count as a restore.
    miss = send("B", [112, 113])
    assert miss["timings"]["ram_cache_tokens"] == 0
    assert call(port, "/health")["session_restores"] == status["session_restores"]
    call(port, "/api/engine", {"action": "clear"})
    assert send("A", short)["choices"] == resumed["choices"]
    print("Shortened parked prompts matched a fresh pass. Unrelated prompts skipped the RAM copy.")


def fixed_allocation(port):
    # Resize changes every fixed cache address. Keep the first session
    # live and make sure the second really survives retirement in RAM.
    def send(key, marker, hit=False):
        query = {
            "prompt": [marker] * 8321,
            "temperature": 0,
            "max_tokens": 17,
            "prompt_cache_key": key,
            "draft": "on",
        }
        result = call(port, RAW, query)
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == (8321 if hit else 0)
        return result

    def resize(n):
        out = call(port, "/api/engine", {"action": "context", "context": n})
        assert not out["paged_kv"] and out["context"] == n
        assert out["kv_bytes"] == 156 * 2**20 + n * 4160
        return out

    a = send("left", 101)
    b = send("right", 502)
    assert a["timings"]["slot"] == 0 and b["timings"]["slot"] == 1
    assert call(port, "/health")["kv_bytes"] == 2 * (156 * 2**20 + 16384 * 4160)
    assert resize(32768)["parked_sessions"] == 1
    assert send("left", 101, True)["choices"] == a["choices"]
    restored = send("right", 502, True)
    assert restored["choices"] == b["choices"]
    assert restored["timings"]["ram_cache_tokens"] == 8321
    small = resize(4096)
    assert small["cached_tokens"] == small["parked_sessions"] == 0
    resize(16384)
    assert send("left", 101)["choices"] == a["choices"]
    print("Fixed KV allocations, live resize, RAM restore and graph invalidation passed.")


def cached_priority(port):
    # Queue B, A, A behind a long read of A in a one-slot server. The
    # first repeat can keep A resident. The second cannot pass B again.
    # No parked slots, so the cache hits establish the execution order.
    document = chat(
        "The inventory has been checked.\n" * 1760 + "Say Rome.",
        prompt_cache_key="A",
        direct=True,
        max_tokens=8,
    )
    other = chat("Say Paris.", prompt_cache_key="B", direct=True, max_tokens=8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        initial = pool.submit(call, port, CHAT, document)
        until(port, lambda s: s["active"] == 1)
        cold = pool.submit(call, port, CHAT, other)
        until(port, lambda s: s["waiting"] == 1)
        first = pool.submit(call, port, CHAT, document)
        until(port, lambda s: s["waiting"] == 2)
        second = pool.submit(call, port, CHAT, document)
        until(port, lambda s: s["waiting"] == 3)
        origin, cached, fresh = initial.result(), first.result(), second.result()
        assert cold.result()["timings"]["queue_ms"] > 0
        assert origin["usage"]["prompt_tokens"] >= 8192
        assert (
            cached["usage"]["prompt_tokens_details"]["cached_tokens"]
            == origin["usage"]["prompt_tokens"]
        )
        assert fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert origin["choices"] == cached["choices"] == fresh["choices"]
    print("A resident session can take one turn ahead of a cold client on a one-slot server.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", default="build/glimmer")
    args = p.parse_args()
    with server("--context", "1M", executable=args.executable, reference=False) as port:
        concurrent(port)
        anonymous_documents(port)
        default_capacity(port)
        protocols(port)
        fairness(port)
        memory_pressure(port)
        window_replay(port)
    with server("--parallel", "2", "--queue", "0", executable=args.executable) as port:
        no_queue(port)
    with server(
        "--parallel", "1", "--queue", "1", "--ram-slots", "1", executable=args.executable
    ) as port:
        overload(port)
        shortened(port)
        call(port, "/api/engine", {"action": "clear"})
        parking(port)
    with server(
        "--no-paged-kv", "--context", "16K", "--parallel", "2", executable=args.executable
    ) as port:
        fixed_allocation(port)
    with server(
        "--parallel", "1", "--queue", "3", "--ram-slots", "0", executable=args.executable
    ) as port:
        cached_priority(port)


if __name__ == "__main__":
    main()
