"""Exercise the real launcher with a private PID file, loopback port and unloaded model."""

import json
import os
import pty
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path


def run(root):
    # Use a copy so /proc/PID/exe identifies only our temporary test instance.
    shutil.copy2("run-glimmer.sh", root)
    (root / "tools").mkdir()
    shutil.copy2("tools/session_report.py", root / "tools")
    shutil.copy2("build/glimmer", root)
    (root / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(launcher_test NONE)\n"
        "configure_file(glimmer glimmer COPYONLY)\n"
        "add_custom_target(glimmer)\n"
    )

    def launcher(*args, check=True):
        p = subprocess.run(
            ["./run-glimmer.sh", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if check:
            assert p.returncode == 0, (p.stdout, p.stderr)
        return p

    def status():
        return json.loads(launcher("status").stdout.splitlines()[-1])

    host = "127.0.0.2"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    options = ["--host", host, "--port", str(port), "--start-unloaded"]
    master, slave = pty.openpty()

    def wait_for(text):
        output = b""
        deadline = time.monotonic() + 15
        while text not in output:
            if time.monotonic() > deadline:
                raise TimeoutError(output)
            if select.select([master], [], [], 0.2)[0]:
                output += os.read(master, 4096)
        return output

    viewer = subprocess.Popen(
        ["./run-glimmer.sh", "start", "--fast-prefill", *options],
        cwd=root,
        stdout=slave,
        stderr=slave,
        stdin=subprocess.DEVNULL,
    )
    try:
        assert b"Following" in wait_for(b"Glimmer ready")
        first = status()
        assert first["host"] == host and first["port"] == port
        assert (first["parallel"], first["queue_limit"], first["ram_slots"]) == (
            4,
            5,
            5,
        )
        assert (
            first["state"] == "unloaded"
            and first["fast_prefill"]
            and first["context"] == 262144
        )
        client = HTTPConnection(host, port, timeout=5)
        client.request("GET", "/v1/models")
        assert (
            json.loads(client.getresponse().read())["data"][0]["context_length"]
            == 262144
        )
        wait_for(b"GET /v1/models")
        client.request(
            "GET",
            "/missing?query=hidden-value",
            headers={"X-Glimmer-Session": "private-key"},
        )
        error = client.getresponse()
        assert error.status == 404 and json.loads(error.read())["error"]["code"] == 404
        observed = wait_for(b"HTTP 404  GET /missing  unknown route")
        assert b"hidden-value" not in observed and b"private-key" not in observed
        client.request("GET", "/v1/models/missing")
        error = client.getresponse()
        assert error.status == 404 and json.loads(error.read())["error"]["code"] == 404
        wait_for(b"HTTP 404  GET /v1/models/missing  unknown model")
        client.close()
        assert Path(f"/proc/{viewer.pid}/exe").resolve().name == "tail"
        viewer.send_signal(signal.SIGINT)
        viewer.wait(5)
        assert status()["pid"] == first["pid"]
        repeated = launcher("start", *options).stdout
        assert "Already running" in repeated and "Model unloaded" in repeated
        assert "Glimmer is listening" in launcher().stdout
        assert status()["pid"] == first["pid"]
        launcher("context", "1M")
        assert status()["context"] == 1048576
        (root / "before").write_text(launcher("status").stdout)
        after = status()
        after["totals"].update(completed=2, busy_ms=500, completion_tokens=127)
        (root / "after").write_text(json.dumps(after))
        compare = ("report", "--between", "before", "after")
        assert "254.0 output tok/s" in launcher(*compare).stdout
        after["queued"] = 1
        (root / "after").write_text(json.dumps(after))
        assert "while idle" in launcher(*compare, check=False).stderr
        after.update(queued=0, pid=-1)
        (root / "after").write_text(json.dumps(after))
        assert "same server" in launcher(*compare, check=False).stderr
        print("Live terminal logs, independent viewer exit and context switch passed.")
    finally:
        launcher("stop")
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait(5)
        os.close(slave)
        os.close(master)

    try:
        detached = launcher("start", *options, "--no-fast-prefill", "--detach")
        assert "Glimmer ready" in detached.stdout and not status()["fast_prefill"]
    finally:
        launcher("stop")
    assert launcher("status", check=False).returncode != 0
    assert "Glimmer is stopped" in launcher("logs").stdout
    # Combine old and new log formats. Durations implied by the logged
    # decode rates are 1 and 0.5 seconds, with 150 post-prompt tokens.
    (root / "build/server.log").write_text(
        "chatcmpl-123-1  500 prompt (0 cached, 500.0 tok/s), 51 generated "
        "(8 reasoning, 50.0 tok/s), 2.0 s, stop\n"
        "chatcmpl-123-2  generate 80/101\n"
        "chatcmpl-123-2  slot 1  1000 prompt (500 cached, 1000.0 tok/s), 101 generated "
        "(0 reasoning, 200.0 tok/s), 1.0 s, tool_calls, first token 502.5 ms, "
        "tool ready 1002.5 ms  queued 2 ms, batch 2\n"
    )
    report = launcher("report").stdout
    assert (
        "2 completed" in report and "100.0 tok/s" in report and "666.7 tok/s" in report
    )
    assert "152 tokens" in report and "500 cached" in report and "1,002.5 ms" in report
    limited = launcher("report", "--min-prompt", "501").stdout
    assert (
        limited == launcher("report", "--last", "1").stdout and "200.0 tok/s" in limited
    )
    (root / "sizes.log").write_text(
        (root / "build/server.log").read_text()
        + "cmpl-123-3  slot 2  8192 prompt (8192 cached, 0.0 tok/s), "
        "1 generated (0 reasoning, 0.0 tok/s), 0.0 s, stop, first token 1.5 ms, first text 1.5 ms\n"
        "cmpl-123-4  slot 2  8193 prompt (8193 cached, 0.0 tok/s), "
        "1 generated (0 reasoning, 0.0 tok/s), 0.0 s, length, first token 0.0 ms\n"
        "cmpl-123-5  slot 3  1048575 prompt (0 cached, 2100.0 tok/s), "
        "1 generated (0 reasoning, 0.0 tok/s), 499.3 s, length\n"
    )
    groups = launcher("report", "--by-context", "sizes.log").stdout
    assert "2 cold, 1 partial, 2 full prompt hits" in groups
    assert "1 with 129–2,048" in groups
    rows = [line.split() for line in groups.splitlines() if " to " in line]
    assert rows == [
        ["0", "to", "8K", "3", "89.7%", "666.7", "153", "100.0", "252.0", "1.5"],
        [">8K", "to", "16K", "1", "100.0%", "-", "1", "-", "0.0", "-"],
        [">512K", "to", "1M", "1", "0.0%", "2,100.0", "1", "-", "-", "-"],
    ], rows
    assert "on its own" in launcher(*compare, "--by-context", check=False).stderr
    print(
        "Offline log reports, context groups, filters and aggregate throughput checks passed."
    )
    with socket.socket() as busy:
        busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        busy.bind((host, port))
        busy.listen()
        failed = launcher("start", *options, check=False)
        assert failed.returncode != 0 and "Cannot listen" in failed.stderr
        assert "Glimmer ready" not in failed.stdout
    print("Detached startup, explicit overrides and occupied-port checks passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        run(Path(tmp))
