"""Run Pi locally with an isolated profile, a synthetic checkout and the read tool only."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from agent_loop import fixture
from api import call, server


def check_pi(port, root, prefix, api):
    exe = shutil.which("pi")
    if not exe:
        raise RuntimeError("The Pi CLI is required for this integration test")
    config = root / "config"
    config.mkdir()
    project = root / "fixture"
    project.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(root),
        "PI_OFFLINE": "1",
        "PI_CODING_AGENT_DIR": str(config),
        "LANG": "C.UTF-8",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    # All configuration and history in this test are disposable. Never
    # probe a user's provider list, API keys, skills, extensions or agents.
    profile = json.loads(Path("tools/pi-models.json").read_text())
    local = profile["providers"]["glimmer-local"]
    local["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    if api == "responses":
        local["api"] = "openai-responses"
        local.pop("compat")
    model = local["models"][0]
    model["contextWindow"] = call(port, "/api/status")["context"]
    model["samplingParams"] = {"temperature": 0, "seed": 41}
    (config / "models.json").write_text(json.dumps(profile))
    (project / "build_info.py").write_text('BUILD_NAME = "sundial-6127"\n')
    args = [
        exe,
        "--offline",
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-context-files",
        "--no-mcp",
        "--no-prompt-templates",
        "--no-themes",
        "--no-approve",
        "--tools",
        "read",
        "--model",
        "glimmer-local/glimmer",
        "--thinking",
        "low",
        "--mode",
        "json",
        "--print",
    ]
    if prefix:
        index, actual = fixture(port, prefix, 0)
        registry = root / "registry.txt"
        registry.write_text("This code is the base service registry.\n" + index + "\nEnd of registry.")
        args += ["--append-system-prompt", str(registry)]
        print(f"Added a {actual:,}-token registry.", flush=True)
    args.append(
        "Read build_info.py with the read tool exactly once, then reply with only the value "
        "of the BUILD_NAME constant. Omit the quotes."
    )
    start = time.monotonic()
    result = subprocess.run(
        args, check=False, cwd=project, env=env, text=True, capture_output=True, timeout=4000
    )
    if result.returncode:
        raise RuntimeError(f"{result.stderr[-600:]} {result.stdout[-600:]}")
    rows, tools = [], []
    for line in result.stdout.splitlines():
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        if rec.get("type") == "tool_execution_start":
            tools.append(rec["toolName"])
            print("Tool", rec["toolName"], rec["args"], flush=True)
            assert Path(rec["args"]["path"]).name == "build_info.py"
        elif rec.get("type") == "message_end":
            msg = rec["message"]
            if msg["role"] == "assistant":
                if msg.get("errorMessage"):
                    raise RuntimeError(msg["errorMessage"])
                usage = msg["usage"]
                print(msg["stopReason"], usage, flush=True)
                rows.append(msg)
    assert tools == ["read"] and len(rows) == 2, (tools, len(rows), result.stderr[-320:])
    text = "".join(x["text"] for x in rows[1]["content"] if x["type"] == "text")
    assert text.strip().strip(chr(96)).strip("\"'.") == "sundial-6127", text
    assert rows[0]["usage"]["input"] >= prefix - 32
    assert rows[1]["usage"]["cacheRead"] >= max(100, prefix - 10240)
    print(f"Verified a Pi read and answer in {time.monotonic() - start:.2f} s with local prefix reuse.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--context", default="256K", choices=("256K", "1M"))
    parser.add_argument("--api", default="chat", choices=("chat", "responses"))
    parser.add_argument("--sparse-prefill", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    args = parser.parse_args()
    opts = ["--sparse-prefill"] if args.sparse_prefill else []
    if args.fast_prefill:
        opts.append("--fast-prefill")
    with (
        tempfile.TemporaryDirectory(prefix="glimmer-pi-") as work,
        server("--context", args.context, *opts, executable=args.executable) as port,
    ):
        check_pi(port, Path(work), args.prefix, args.api)


if __name__ == "__main__":
    main()
