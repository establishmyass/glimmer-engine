"""Generate OCR and video fixtures, then exercise the local HTTP and CLI paths."""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

from api import call, chat, server


def label(directory, content, size=(896, 336)):
    path = directory / (content.replace(" ", "-") + ".png")
    subprocess.run(
        [
            "magick",
            "-size",
            f"{size[0]}x{size[1]}",
            "xc:white",
            "-font",
            "DejaVu-Sans-Bold",
            "-pointsize",
            "112",
            "-gravity",
            "center",
            "-fill",
            "black",
            "-annotate",
            "+0+0",
            content,
            str(path),
        ],
        check=True,
    )
    return path


def color_movie(directory):
    path = directory / "sequence.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=448x252:d=2:rate=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=448x252:d=2:rate=24",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def part(path):
    video = path.suffix == ".mp4"
    tag = "video_url" if video else "image_url"
    mime = "video/mp4" if video else "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": tag, tag: {"url": f"data:{mime};base64,{data}"}}


def request(question, *items, **options):
    return chat([*items, {"type": "text", "text": question}], max_tokens=200, **options)


def test(port, first, other, movie, large, metadata):
    endpoint = "/v1/chat/completions"
    prompt = "What text is shown? Reply with only the text."
    one, two, clip = part(first), part(other), part(movie)
    for uri in ("file:///example.png", "https://example.org/test.jpg", "data:image/png;base64,AAA="):
        payload = request(prompt, {"type": "image_url", "image_url": {"url": uri}})
        assert "error" in call(port, "/api/tokenize", payload, expect=400)
        if not metadata:
            assert "error" in call(port, endpoint, payload, expect=400)
    for options in ({"max_frames": 900}, {"max_video_frame_tokens": 10000}):
        assert "error" in call(port, "/api/tokenize", request(prompt, clip, **options), expect=400)

    def tokens(req):
        value = call(port, "/api/tokenize", req)
        assert value["count"] == len(value["tokens"])
        assert all(0 <= i < 202048 for i in value["tokens"])
        return value["tokens"]

    image_ids = tokens(request(prompt, one))
    assert image_ids.count(200092) == 384
    assert tokens(request(prompt, one, two)).count(200092) == 768
    assert tokens(request(prompt, one, max_image_tokens=96)).count(200092) <= 96
    video_ids = tokens(request(prompt, clip))
    assert video_ids.count(200087) == 3
    assert 100 <= video_ids.count(200092) <= 160
    print("Media counts, timestamp separators, input limits and data URLs passed.", flush=True)
    if metadata:
        assert call(port, "/api/status")["state"] == "unloaded"
        return

    def run(req, expect=(), cached=False):
        ids = tokens(req)
        result = call(port, endpoint, req, timeout=180)
        answer = result["choices"][0]["message"]["content"]
        usage = result["usage"]
        info = usage["prompt_tokens_details"]
        assert usage["prompt_tokens"] == len(ids)
        assert info["visual_tokens"] == ids.count(200092)
        assert info["cached_visual_tokens"] == (info["visual_tokens"] if cached else 0)
        print(repr(answer), info, "media ms", round(result["timings"]["vision_ms"], 1), flush=True)
        assert all(word in answer.casefold() for word in expect)
        assert result["choices"][0]["finish_reason"] == "stop"
        return answer, info["cached_tokens"]

    answer, _ = run(request(prompt, one), ["river", "491"])
    same, reuse = run(request(prompt, one), ["river", "491"], cached=True)
    assert same == answer and reuse == len(image_ids)
    # Same geometry, same number of placeholder tokens, different pixels.
    changed, reuse = run(request(prompt, two), ["cloud", "852"])
    assert changed != answer and reuse < len(image_ids) - 384
    run(request(prompt, two, max_image_tokens=192), ["cloud", "852"])
    run(request("Transcribe both labels in order.", one, two), ["river", "491", "cloud", "852"])
    seq, _ = run(
        request(
            "Give only the name of the initial color and the name of the final color, in order.", clip
        ),
        ["red", "blue"],
    )
    assert seq.lower().find("red") < seq.lower().find("blue")
    call(port, "/api/engine", {"action": "clear"})
    _, reused = run(request(prompt, one), ["river", "491"])
    assert reused == 0
    if large:
        big = request(prompt, part(large))
        assert tokens(big).count(200092) == 4096
        run(big, ["green", "713"])
    assert call(port, "/api/status")["vision_loaded"]


def test_cli(image):
    result = subprocess.run(
        [
            "build/glimmer",
            "ask",
            "--image",
            str(image),
            "What does the text say?",
            "--effort",
            "low",
            "--temperature",
            "0",
            "-n",
            "150",
            "--json",
            "--quiet",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    value = json.loads(result.stdout)
    assert "RIVER 491" in value["content"].upper(), value
    print("CLI OCR passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", action="store_true", help="exercise media decoding without loading the GPU"
    )
    parser.add_argument("--full-size", action="store_true", help="also process a 4096-token image")
    parser.add_argument("--context", help="Server context capacity (e.g. 1M)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        first = label(directory, "RIVER 491")
        other = label(directory, "CLOUD 852")
        movie = color_movie(directory)
        large = label(directory, "GREEN 713", (1792, 1792)) if args.full_size else None
        options = ("--context", args.context) if args.context else ()
        with server("--start-unloaded", *options) as port:
            test(port, first, other, movie, large, args.metadata)
        if not args.metadata:
            test_cli(first)
