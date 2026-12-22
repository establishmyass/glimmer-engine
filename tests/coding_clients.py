"""Compare four independent coding sessions run in series and at the same time.

The server stays loaded. Each group starts with empty caches. After the start
signal each client issues its next request as soon as the previous one ends.
All file contents are synthetic. The harness only checks and returns read_file.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from coding_session import TASKS, repository, run


def group(port, args, repos, simultaneous):
    mode = "concurrent" if simultaneous else "serial"
    call(port, "/api/engine", {"action": "clear"})
    start_state = call(port, "/health")
    gate = threading.Barrier(len(repos) + 1, timeout=30) if simultaneous else None

    def session(client):
        trace = []

        def record(row):
            # elapsed_ms is measured from the request to the last SSE event.
            # This callback runs just after the client has parsed that event.
            if "elapsed_ms" in row:
                row["end_ms"] = (time.perf_counter() - start) * 1000
            trace.append(row)

        if gate:
            gate.wait()
        started = time.perf_counter()
        run(port, args, client=client, repo=repos[client], record=record)
        wall = time.perf_counter() - started
        info, *events = trace
        assert len(events) == 2 * len(TASKS) and events[0]["cached"] == 0
        return {"client": client, "seconds": wall, "settings": info, "events": events}

    print(f"Starting {mode} coding sessions", file=sys.stderr, flush=True)
    if simultaneous:
        with ThreadPoolExecutor(max_workers=len(repos)) as workers:
            futures = [workers.submit(session, i) for i in range(len(repos))]
            start = time.perf_counter()
            gate.wait()
            results = [job.result() for job in futures]
            seconds = time.perf_counter() - start
    else:
        start = time.perf_counter()
        results = [session(i) for i in range(len(repos))]
        seconds = time.perf_counter() - start
    end = call(port, "/health")
    peak = max(e["timings"]["peak_batch"] for r in results for e in r["events"])
    if simultaneous:
        assert end["peak_active"] == len(repos) and peak >= 2
    else:
        assert peak == 1
    result = {
        "mode": mode,
        "seconds": seconds,
        "peak_batch": peak,
        "batches": end["batches"] - start_state["batches"],
        "draft_batches": end["draft_batches"] - start_state["draft_batches"],
        "clients": results,
    }
    print(json.dumps(result), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", default="build/glimmer")
    p.add_argument("--clients", type=int, choices=(2, 3, 4), default=4)
    p.add_argument("--prefix", type=int, default=16384)
    p.set_defaults(temperature=0.7, effort="medium", draft="auto")
    args = p.parse_args()
    with server("--fast-prefill", executable=args.executable) as port:
        repos = [repository(port, args.prefix, i) for i in range(args.clients)]
        serial = group(port, args, repos, False)
        together = group(port, args, repos, True)
        for a, b in zip(serial, together, strict=True):
            for i, (left, right) in enumerate(zip(a["events"], b["events"], strict=True)):
                for key in (
                    "phase",
                    "prompt",
                    "sha256",
                    "generated",
                    "reasoning",
                    "tools",
                    "finish",
                ):
                    assert left[key] == right[key], (a["client"], i, key, left[key], right[key])
        print("All tools and replies matched the serial control.", file=sys.stderr)


if __name__ == "__main__":
    main()
