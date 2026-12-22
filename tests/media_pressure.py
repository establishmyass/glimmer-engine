"""Reclaim an idle vision encoder and reuse its cached features on a 24 GiB card."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from api import call, chat, server
from media import label, part, request
from parallel import CHAT, until


def run(port, first, second):
    def read(image, expected):
        payload = request(
            "What text is shown? Reply with only the text.", image, prompt_cache_key="photo"
        )
        output = call(port, CHAT, payload)
        text = output["choices"][0]["message"]["content"]
        assert expected in text.upper(), text
        return output["usage"]

    photo = part(first)
    before = read(photo, "RIVER 491")
    assert before["prompt_tokens_details"]["visual_tokens"] == 384
    # Bring up all three slots. The budgets below would consume roughly
    # 5 GiB if both streams went to the limit. End the long stream early.
    small = chat(
        "What is the capital of Italy? City name only.",
        direct=True,
        draft="on",
        max_tokens=8,
    )
    for key in ("book", "quick"):
        call(port, CHAT, dict(small, prompt_cache_key=key))
    state = call(port, "/health")
    assert state["vision_loaded"] and len(state["slots"]) == 3, state
    long = chat(
        "Write 500 separate Python functions, each with an example.",
        direct=True,
        draft="on",
        stream=True,
        max_tokens=1048576,
        prompt_cache_key="book",
    )
    reading = call(port, CHAT, long, stream=True)
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            assert reading.readline().startswith(b"data: ")
            until(port, lambda s: s["decoding"] == 1)
            quick = dict(small, prompt_cache_key="quick", max_tokens=262144)
            reply = worker.submit(call, port, CHAT, quick).result(timeout=10)
            assert "Rome" in reply["choices"][0]["message"]["content"]
            state = until(port, lambda s: s["active"] == 1)
            assert state["decoding"] and not state["vision_loaded"], state
            assert state["session_evictions"] == 0 and len(state["slots"]) == 3
        finally:
            reading.close()
    until(port, lambda s: not s["active"])
    reused = read(photo, "RIVER 491")["prompt_tokens_details"]
    assert (
        reused["cached_visual_tokens"] == 384 and reused["cached_tokens"] == before["prompt_tokens"]
    )
    assert not call(port, "/health")["vision_loaded"]
    different = read(part(second), "CLOUD 852")["prompt_tokens_details"]
    assert different["cached_visual_tokens"] == 0
    assert call(port, "/health")["vision_loaded"]
    print("Two text budgets fit. Reused the photo and its prompt without reloading the encoder.")
    print("A different photo reloaded the encoder and produced the new text.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        first = label(Path(tmp), "RIVER 491")
        second = label(Path(tmp), "CLOUD 852")
        with server(
            "--context", "1M", "--parallel", "3", "--fast-prefill", executable=args.executable
        ) as port:
            run(port, first, second)
