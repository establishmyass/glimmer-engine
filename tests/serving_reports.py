"""Exercise serving benchmark recovery and data checks without a GPU."""

import fcntl
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bench_serving as bench
import serving_results


class BenchmarkFiles(unittest.TestCase):
    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            program = root / "glimmer"
            program.write_bytes(b"first build")
            folder = root / "bench"
            index = folder / "runs.jsonl"

            def simulate(name, directory):
                for result in bench.outputs(directory, name):
                    result.write_text('{"value":42}\n')
                return 1.25

            def run(*options):
                argv = ["bench_serving", "--out", str(folder), *options]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(bench, "PROGRAM", program),
                    patch.object(bench, "run", simulate),
                ):
                    bench.main()

            run("--cases", "256k", "serving")
            with self.assertRaisesRegex(ValueError, "Incomplete benchmark"):
                serving_results.verify_runs(folder)

            # Both the log and unfinished measurements survive the retry.
            log = folder / "final-coding.log"
            temp = folder / "final-coding.jsonl.partial"
            log.write_text("aborted")
            temp.write_text("interrupted output")
            run("--resume", "--cases", "serving", "coding")
            (previous,) = folder.glob("previous-coding-*")
            self.assertEqual((previous / log.name).read_text(), "aborted")
            self.assertEqual((previous / temp.name).read_text(), "interrupted output")
            self.assertEqual(len(index.read_text().splitlines()), 3)
            with index.open() as locked:
                fcntl.flock(locked, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    run("--resume")
            run("--resume", "--cases", *bench.CASES)
            self.assertEqual(len(index.read_text().splitlines()), len(bench.CASES))
            serving_results.verify_runs(folder)
            qa = folder / "verification.json"
            qa.write_text(json.dumps({"executable_sha256": "another build"}))
            with self.assertRaisesRegex(ValueError, "different executables"):
                serving_results.verify_runs(folder)

            stress = folder / "soak.jsonl"
            stress.write_text('{"verified":64,"changes":{"incomplete":1},"restores":27}\n')
            fingerprint = json.loads(index.read_text().splitlines()[0])["sha256"]
            summary = {
                "cycles": 1,
                "requests_verified": 64,
                "stream_interruptions": 1,
                "restores": 27,
                "sha256": hashlib.sha256(stress.read_bytes()).hexdigest(),
            }
            qa.write_text(json.dumps({"executable_sha256": fingerprint, "session_soak": summary}))
            serving_results.verify_runs(folder)
            stress.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed session stress test"):
                serving_results.verify_runs(folder)
            qa.write_text(json.dumps({"executable_sha256": fingerprint}))
            gpu = folder / "gpu-samples.json"
            gpu.write_text(json.dumps({"executable_sha256": fingerprint, "groups": []}))
            with self.assertRaisesRegex(ValueError, "GPU observations"):
                serving_results.verify_runs(folder)

            program.write_bytes(b"new build")
            with self.assertRaisesRegex(ValueError, "executable changed"):
                run("--resume")
            program.write_bytes(b"first build")
            (folder / "final-256k-decode.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "output changed"):
                run("--resume")


if __name__ == "__main__":
    unittest.main()
