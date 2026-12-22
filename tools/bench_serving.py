"""Run one or more local HTTP workloads with the current build, recording each result once."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "docs/benchmarks/serving"
PROGRAM = ROOT / "build/glimmer"
COMMON = " --tokens 256 --rounds 3 --serial-control --edits 2"
LEDGERS = {
    level.lower(): f"linked_records --context {level} --seed 31415 --count 24 --fast-prefill"
    for level in ("32K", "64K", "128K", "256K", "512K", "768K", "1M")
}
CASES = {
    "serving": "serving --length 16384" + COMMON,
    "burst": "queue_burst --ram-slots 2",
    "burst-5": "queue_burst",
    "coding": "coding_session",
    "agent": "agent_loop --fast-prefill",
    **LEDGERS,
    "mixed": "workloads --fast-prefill --lengths 32768 131072 261120",
    "4x256": "serving --length 261120 --clients 4" + COMMON,
    "readers": "serving --lengths 131072 65536 32768 12288 --clients 4 --rounds 0",
    "overlap64": "overlap",
    "file": "overlap --prefix 24576 --length 4096 --tokens 768 --rounds 2",
    "sustained": "overlap --length 32768 --tokens 384 --sustain",
    "late": "overlap --prefix 228000 --length 32768 --tokens 384 --sustain --clients 1 --rounds 1",
    "arrival": "arrival",
    "arrival-large": "arrival --prompt-length 5310",
    "unrestricted": "wide_sampling",
    "repetition": "repetition --include-off",
    "hybrid": "serving --context 1M --first-length 1047552 --length 16384 --clients 4" + COMMON,
    "shared-256k": "shared_prompt --context 256K",
    "shared-1m": "shared_prompt --context 1M",
    "live-256k": "branch_arrival --context 256K",
    "live-1m": "branch_arrival --context 1M --shared-only",
    "coding-clients": "coding_clients",
}


def binary_hash():
    return hashlib.sha256(PROGRAM.read_bytes()).hexdigest()


def outputs(folder, name):
    stem = "final-" + name
    paths = [folder / (stem + ".jsonl")]
    if name in LEDGERS:
        paths.append(folder / (stem + "-decode.jsonl"))
    return paths


def result_hashes(folder, name):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs(folder, name)}


def completed(summary, folder, fingerprint):
    done = set()
    summary.seek(0)
    for line in summary:
        row = json.loads(line)
        name = row["case"]
        if name not in CASES or name in done or row["sha256"] != fingerprint:
            raise ValueError("Inconsistent runs or executable changed. Use a fresh directory.")
        if row["arguments"] != CASES[name] or row["results"] != result_hashes(folder, name):
            raise ValueError(f"Arguments or output changed for {name}. Use a fresh directory.")
        done.add(name)
    return done


def preserve_attempt(folder, name, paths):
    existing = [p for p in paths if p.exists()]
    if existing:
        saved = Path(tempfile.mkdtemp(dir=folder, prefix=f"previous-{name}-"))
        for path in existing:
            path.rename(saved / path.name)
        print(f"Preserved previous {name} files in {saved}", flush=True)


def run(name, folder):
    test, *options = CASES[name].split()
    paths = outputs(folder, name)
    output = paths[0]
    if len(paths) == 2:
        options += ["--decode-log", str(paths[1]) + ".partial"]
    if name.startswith("shared-"):
        reference = f"final-{name.removeprefix('shared-')}-decode.jsonl"
        options += [
            "--reference",
            str(folder / reference if (folder / reference).is_file() else CONTROL / reference),
        ]
    command = [sys.executable, "-B", "-u", f"tests/{test}.py", *options]
    log = output.with_suffix(".log")
    temp = Path(str(output) + ".partial")
    if any(p.exists() for p in paths):
        raise FileExistsError(output)
    print(f"Running {name}, progress in {log}", flush=True)
    started = time.monotonic()
    with temp.open("xb") as out, log.open("xb") as err:
        status = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=False)
    if status.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-12:]), file=sys.stderr)
        status.check_returncode()
    for result in paths:
        path = Path(str(result) + ".partial")
        if not path.stat().st_size:
            raise ValueError(f"Empty result file {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line)
        path.rename(result)
    elapsed = time.monotonic() - started
    print(f"Finished {name} in {elapsed:.1f} seconds", flush=True)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty result directory.")
    parser.add_argument(
        "--resume", action="store_true", help="Verify saved results and run only missing cases."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cases", nargs="+", choices=CASES, help="Default is serving and coding.")
    mode.add_argument(
        "--full", action="store_true", help="Run every group, including several cold 1M requests."
    )
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "runs.jsonl"
    if args.resume and not index.is_file():
        parser.error("Resume needs an existing runs.jsonl in the output directory.")
    if not args.resume and any(folder.iterdir()):
        parser.error("Choose an empty directory or resume an existing run with --resume.")
    if not PROGRAM.is_file():
        parser.error("Build glimmer first.")
    groups = list(CASES) if args.full else list(dict.fromkeys(args.cases or ["serving", "coding"]))
    fingerprint = binary_hash()
    print(f"Executable SHA-256 {fingerprint}", flush=True)
    with index.open("a+" if args.resume else "x+", encoding="utf-8") as summary:
        fcntl.flock(summary, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completed(summary, folder, fingerprint)
        for name in groups:
            if name in done:
                print(f"Verified {name}, skipping", flush=True)
                continue
            if args.resume:
                paths = outputs(folder, name)
                preserve_attempt(
                    folder,
                    name,
                    [
                        paths[0].with_suffix(".log"),
                        *paths,
                        *(Path(str(p) + ".partial") for p in paths),
                    ],
                )
            seconds = run(name, folder)
            if binary_hash() != fingerprint:
                raise RuntimeError("Executable changed during benchmark")
            print(
                json.dumps(
                    {
                        "case": name,
                        "seconds": seconds,
                        "sha256": fingerprint,
                        "arguments": CASES[name],
                        "results": result_hashes(folder, name),
                    }
                ),
                file=summary,
                flush=True,
            )
        if args.full:
            report = folder / "results.md"
            chart = folder / "serving-4090.html"
            if args.resume:
                preserve_attempt(folder, "report", [report, chart])
            command = [
                sys.executable,
                "-B",
                "tools/serving_results.py",
                str(folder),
                "--controls",
                str(CONTROL),
                "--html",
                str(chart),
            ]
            with report.open("xb") as output:
                subprocess.run(command, cwd=ROOT, stdout=output, check=True)
            print(f"Replies verified. See {report} and {chart}.")


if __name__ == "__main__":
    main()
