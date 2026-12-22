"""Check switching between documents on a live server with optional RAM caching."""

import argparse
import json

from api import call, chat, server
from latency import measure
from long_context import wait_for_idle


def verify(enabled, executable):
    args = ["--ram-cache"] if enabled else []
    with server("--context", "32K", *args, executable=executable) as port:

        def status(action=None, **fields):
            if not action:
                return call(port, "/api/status")
            return call(port, "/api/engine", {"action": action, **fields})

        def check_slot(archived):
            info = status()
            assert info["ram_cache"] is enabled
            assert info["ram_cache_tokens"] == archived
            if archived:
                assert info["ram_cache_bytes"] > 4160 * archived
            else:
                assert info["ram_cache_bytes"] == 0

        def request(name, prompt, restored=False, draft="on", **options):
            payload = dict(prompt=prompt, max_tokens=45, temperature=0, draft=draft, **options)
            result = call(port, "/v1/completions", payload)
            timings = result["timings"]
            used = result["usage"]["prompt_tokens_details"]["cached_tokens"]
            print(
                name,
                len(prompt),
                "restored",
                timings["ram_cache_tokens"],
                "cached",
                used,
                "first token",
                round(timings["first_token_ms"], 2),
                "ms",
                flush=True,
            )
            if restored:
                assert used and timings["ram_cache_tokens"] == used
            else:
                assert not timings["ram_cache_tokens"]
            return result["choices"], used

        def ids(text):
            return call(port, "/api/tokenize", {"content": text})["tokens"]

        # Equal lengths must not trick the drafter into keeping projections
        # from the other text, even after a change in cache capacity.
        end = ids("\nWrite a Python function for binary search.\n")
        a = (ids("Row A: The west panel passed testing.\n") * 1800)[:10627] + end
        b = (ids("Row B: The east panel needs maintenance.\n") * 1800)[:10627] + end
        assert 10000 < len(a) == len(b)
        small = ids("The capital of Italy is")
        check_slot(0)
        first, used = request("first", a)
        assert not used
        check_slot(0)
        before, used = request("interruption", small, draft="off")
        assert used < 10
        check_slot(len(a) if enabled else 0)
        assert status("context", context=1048576)["context"] == 1048576
        replay, used = request("replay", a, enabled)
        assert replay == first and used == (len(a) if enabled else 0)
        check_slot(0)
        if not enabled:
            return
        second, used = request("second", b)
        assert used < 5
        check_slot(len(a))
        repeated, used = request("swap", a, True, draft="off")
        assert repeated == first and used == len(a)
        check_slot(len(b))
        repeated, used = request("swap back", b, True)
        assert repeated == second and used == len(b)
        check_slot(len(a))
        repeated, used = request("live", b)
        assert repeated == second and used == len(b)
        check_slot(len(a))
        edit = a.copy()
        edit[-137] += 3
        expected, used = request("edited", edit, True)
        assert used == len(a) - 137
        check_slot(len(b))
        edit2 = b.copy()
        edit2[-2200] += 3
        via_checkpoint, used = request("early edit", edit2, True)
        assert used == 8192
        check_slot(len(a))
        assert not status("clear")["cached_tokens"]
        check_slot(0)
        assert request("fresh edited", edit, draft="off") == (expected, 0)
        assert request("fresh second edit", edit2, draft="off") == (via_checkpoint, 0)
        check_slot(len(a))
        request("short", small)
        check_slot(len(b))
        assert status("context", context=4096)["cached_tokens"]
        check_slot(0)
        assert status("context", context=32768)["cached_tokens"]
        request("fresh", a)
        # Shrinking can drop just the active sequence or just the spare.
        request("longer", b + [18] * 1024)
        check_slot(len(a))
        assert not status("context", context=11000)["cached_tokens"]
        check_slot(len(a))
        assert request("after resize", a, True) == (first, len(a))
        assert request("short again", small)[0] == before
        check_slot(len(a))
        assert not status("unload")["cached_tokens"]
        check_slot(0)


def without_checkpoints(executable):
    # An edit outside the local ring cannot benefit from a copy to the GPU.
    # Keep the original in RAM so an exact match can still use it later.
    with server("--ram-cache", "--no-checkpoints", "--draft", "off", executable=executable) as port:

        def run(ids, restored=0):
            obj = call(port, "/v1/completions", {"prompt": ids, "max_tokens": 3, "temperature": 0})
            assert obj["timings"]["ram_cache_tokens"] == restored
            assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == restored
            return obj["choices"]

        original = [313] * 11120
        edit = original.copy()
        edit[8478] = 721
        first = run(original)
        run([24])
        second = run(edit)
        assert call(port, "/api/status")["ram_cache_tokens"] == len(original)
        assert run(original, len(original)) == first
        assert run(edit, len(edit)) == second


def idle(executable):
    with server(
        "--idle-timeout", "1", "--idle-cache", "--ram-cache", "--draft", "off", executable=executable
    ) as port:

        def run(prompt):
            return call(port, "/v1/completions", {"prompt": prompt, "max_tokens": 1, "temperature": 0})

        a = [313] * 8261
        first = run(a)
        run([721])
        assert call(port, "/api/status")["ram_cache_tokens"] == len(a)
        wait_for_idle(port, len(a))
        replay = run(a)
        assert replay["choices"] == first["choices"]
        assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] == len(a)
        assert not call(port, "/api/status")["ram_cache_tokens"]


def benchmark(executable, length, context, fast):
    options = ["--fast-prefill"] if fast else []
    with server("--context", context, "--ram-cache", *options, executable=executable) as port:

        def run(name, text, mode):
            payload = chat(
                text,
                max_tokens=32,
                direct=True,
                draft=mode,
                stream=True,
                stream_options={"include_usage": True},
            )
            result = measure(port, payload, allow_empty=True, include_text=True)
            info = call(port, "/api/status")
            print(
                json.dumps(
                    dict(
                        case=name,
                        draft=mode,
                        context=info["context"],
                        slot=info["ram_cache_tokens"],
                        slot_bytes=info["ram_cache_bytes"],
                        **result,
                    )
                ),
                flush=True,
            )
            assert result["finish"] == "stop" and result["first_ms"] is not None
            assert result["cached"] == (result["prompt_tokens"] if name in {"restore", "repeat"} else 0)
            assert bool(result["timings"]["fast_prefill_tokens"]) == (
                fast and result["prompt_tokens"] >= 26624
            )
            if name == "interrupt":
                assert info["ram_cache_tokens"] == n and info["ram_cache_bytes"] > 4160 * n
            else:
                assert info["ram_cache_tokens"] == 0
            return (
                result["text"].strip(" .\n").lower(),
                result["prompt_tokens"],
                result["timings"]["ram_cache_tokens"],
            )

        def count(text):
            return call(port, "/api/tokenize", chat(text, direct=True, return_tokens=False))["count"]

        first = "The access phrase for the blue archive is marigold. Remember this exact word.\n"
        line = "Inventory entry. All routine inspection records passed without changes.\n"
        last = "\nWhat was the access phrase for the blue archive at the beginning? Answer with just that word."
        fixed = count(first + last)
        step = round((count(first + line * 100 + last) - fixed) / 100)
        text = first + line * ((length - fixed) // step) + last
        answer, n, cached = run("fresh", text, "on")
        assert answer == "marigold" and abs(n - length) < 20 and not cached
        for i in range(3):
            assert (
                run(
                    "interrupt", "What is the capital of Italy? Answer with the city name only.", "auto"
                )[0]
                == "rome"
            )
            assert run("restore", text, "off" if i == 0 else "auto") == ("marigold", n, n)
        assert run("repeat", text, "auto") == ("marigold", n, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--executable", default="build/glimmer")
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--context", default="256K")
    ap.add_argument("--fast-prefill", action="store_true")
    args = ap.parse_args()
    if args.tokens:
        benchmark(args.executable, args.tokens, args.context, args.fast_prefill)
        return
    for enabled in (False, True):
        verify(enabled, args.executable)
    without_checkpoints(args.executable)
    idle(args.executable)
    print("Document switches, edits, cache invalidation and idle unload passed.")


if __name__ == "__main__":
    main()
