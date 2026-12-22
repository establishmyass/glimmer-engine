"""Keep standard OpenAI streams alive during long prefill and queue waits."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, chat, server


def collect(response, started, *, raw=False, failed=False):
    comments = 0
    content = ""
    error = None
    reason = None
    usage = None
    for line in response:
        if not line.strip():
            continue
        if line.startswith(b":"):
            assert line.strip() == b": keep-alive"
            comments += 1
            continue
        if line.strip() == b"data: [DONE]":
            break
        assert line.startswith(b"data: ")
        obj = json.loads(line[6:])
        assert "glimmer" not in obj
        if "error" in obj:
            error = obj["error"]
        elif obj.get("choices"):
            choice = obj["choices"][0]
            content += choice["text"] if raw else choice["delta"].get("content", "")
            reason = choice["finish_reason"] or reason
        else:
            usage = obj["usage"]
    else:
        raise ValueError("Premature EOF")
    elapsed = time.monotonic() - started
    print(f"Stream lasted {elapsed:.2f} s, {comments} comments, {content!r}", flush=True)
    assert comments and elapsed > 8
    if failed:
        assert not content and error["code"] == 400 and "max_tokens" in error["message"]
    else:
        assert not error and reason and usage and usage["completion_tokens"] > 0
        assert content.strip(". \n") in ({"Paris"} if raw else {"marigold"})


def test(port):
    text = (
        "The access phrase for the blue archive is marigold. Remember this exact word.\n"
        + "Inventory entry. All routine inspection records passed without changes.\n" * 8000
        + "What was the access phrase for the blue archive at the beginning? Answer with just that word."
    )
    opts = {"stream": True, "stream_options": {"include_usage": True}}
    started = time.monotonic()
    # getresponse() returns at the opening assistant role event. Queue the
    # other requests while the first document is still being evaluated.
    primary = call(
        port, "/v1/chat/completions", chat(text, direct=True, **opts), stream=True, timeout=8
    )

    def queued(invalid):
        payload = {
            "prompt": "The capital of France is",
            "temperature": 0,
            "max_tokens": 0 if invalid else 1,
        }
        start = time.monotonic()
        stream = call(port, "/v1/completions", payload | opts, stream=True, timeout=8)
        collect(stream, start, raw=True, failed=invalid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        others = [pool.submit(queued, bad) for bad in (False, True)]
        collect(primary, started)
        for result in others:
            result.result()
    # A synchronous failure before any bytes are sent still uses HTTP 400.
    call(port, "/v1/completions", {"prompt": "x", "max_tokens": 0, **opts}, expect=400)
    print("Long prefill, queued completion and queued error passed an 8 s read timeout.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    with server("--parallel", "1", executable=parser.parse_args().executable) as port:
        test(port)
