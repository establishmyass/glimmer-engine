"""Compare the first model token and first visible text across browser effort settings."""

import argparse
import json

from api import call, chat, server
from latency import measure

TASKS = {
    "planning": "A train leaves at 13:50 and takes 95 minutes. When does it arrive? Answer in HH:MM.",
    "explanation": (
        "Explain the difference between RAM and the SSD in a laptop to a new computer user. "
        "Use two short sentences."
    ),
    "code": (
        "Write a short Python function that tests whether a string is a palindrome, ignoring "
        "case, whitespace and punctuation. Include two examples."
    ),
}
MODES = ("direct", "low", "medium", "high", "xhigh")
SEEDS = (203, 331, 479)


def run(executable):
    with server(executable=executable) as port:
        call(port, "/v1/chat/completions", chat("Say hello.", direct=True, draft="on", max_tokens=32))
        for step, seed in enumerate(SEEDS):
            for index, (task, prompt) in enumerate(TASKS.items()):
                # Rotate which mode gets the first run of each prompt.
                start = (step * len(TASKS) + index) % len(MODES)
                for mode in MODES[start:] + MODES[:start]:
                    call(port, "/api/engine", {"action": "clear"})
                    body = chat(
                        prompt,
                        reasoning_effort="low" if mode == "direct" else mode,
                        direct=mode == "direct",
                        current_date="2026-12-21",
                        draft="auto",
                        stream=True,
                        stream_options={"include_usage": True},
                        glimmer_events=True,
                        temperature=1,
                        top_p=0.95,
                        top_k=64,
                        sampler="gumbel",
                        seed=seed,
                        max_tokens=4096,
                    )
                    reply = measure(port, body, allow_empty=True)
                    print(json.dumps(dict(task=task, mode=mode, seed=seed, **reply)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    run(parser.parse_args().executable)
