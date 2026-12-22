"""All sampling decisions should match with and without the optional DFlash-2 model."""

from api import call, chat, server


def switch_modes(port):
    # Begin without a draft model, save a prompt beyond the ring and
    # change both drafting and sampling settings on subsequent requests.
    req = chat(
        "Background.\n"
        + "Acorns grow into oak trees.\n" * 840
        + "Give three fun facts about oak trees in complete sentences.",
        direct=True,
        seed=7184,
    )
    path = "/v1/chat/completions"
    first = call(port, path, dict(req, draft="off", max_tokens=1))
    tokens = first["usage"]["prompt_tokens"]
    assert tokens > 4096 and first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert not call(port, "/api/status")["draft_loaded"]
    for k in (64, 256, 0, 1):
        options = dict(req, top_k=k, temperature=0.85, max_tokens=40)
        drafted = call(port, path, dict(options, draft="on"))
        single = call(port, path, dict(options, draft="off"))
        assert drafted["timings"]["draft_blocks"] > 0
        assert drafted["choices"] == single["choices"], k
        for response in (drafted, single):
            assert response["usage"]["prompt_tokens_details"]["cached_tokens"] == tokens, k
    print(f"Reused all {tokens} prompt tokens with drafting off/on and top-k 64, 256, 0 and 1.")


def test(port):
    cases = [
        chat(
            "Write a tested Python function for stable merge sort. Use no external packages.",
            temperature=0,
            reasoning_effort="medium",
            max_tokens=2048,
        ),
        chat(
            "Explain how shadows change over the course of a day, in three paragraphs.",
            temperature=1,
            max_tokens=1024,
        ),
        chat(
            "Write a 160 word mystery story that takes place at a lighthouse.",
            temperature=0.8,
            max_tokens=1024,
            direct=True,
            frequency_penalty=0.25,
            presence_penalty=0.2,
        ),
        chat("Count up from 1 to 75, comma-separated.", temperature=0.6, max_tokens=1024),
        chat(
            "Summarize this sequence in a few words.\n" + "lily rose oak " * 1400,
            temperature=0.7,
            max_tokens=512,
        ),
    ]
    for i, data in enumerate(cases):
        rows = []
        for mode in ["on", "off"]:
            reply = call(port, "/v1/chat/completions", dict(data, draft=mode, seed=203))
            t = reply["timings"]
            print(
                f"{i} {mode} {reply['usage']['completion_tokens']} tokens, {t['tokens_per_second']:.2f} tok/s, "
                f"{t['tokens_per_block']:.2f} tok/block, {t['draft_blocks']} blocks",
                flush=True,
            )
            if mode == "on":
                assert t["draft_blocks"] > 0
            choice = reply["choices"][0]
            assert choice["finish_reason"] == "stop" and choice["message"]["content"].strip(), i
            rows.append(reply)
        assert rows[0]["choices"] == rows[1]["choices"], i
        assert rows[0]["usage"]["completion_tokens"] == rows[1]["usage"]["completion_tokens"], i
        assert (
            rows[0]["usage"]["completion_tokens_details"]
            == rows[1]["usage"]["completion_tokens_details"]
        ), i
    for sampler in ("gumbel", "cdf"):
        request = chat(
            "Write an engaging short story about a library on the Moon.",
            direct=True,
            temperature=0.85,
            top_p=0.91,
            top_k=43,
            max_tokens=85,
            sampler=sampler,
            seed=14576,
        )
        first = None
        for width in (0, 4, 8, 16, 32):
            response = call(
                port,
                "/v1/chat/completions",
                dict(request, draft="on" if width else "off", draft_nodes=width),
            )
            result = response["choices"][0]
            assert result["message"]["content"]
            if first is None:
                first = result
            assert first == result, (sampler, width)
            assert (response["timings"]["draft_blocks"] > 0) == (width > 0)
    print("All tree widths agree with sequential inverse-CDF and shared Gumbel sampling.")
    print("Greedy and seeded sampling match target decoding")


if __name__ == "__main__":
    with server() as port:
        switch_modes(port)
        test(port)
