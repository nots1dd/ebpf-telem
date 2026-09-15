import os
import tempfile
import unittest

from controller.telemetry import TelemetryTail


class TelemetryTailTest(unittest.TestCase):
    def test_missing_file(self):
        tail = TelemetryTail("/nonexistent/telemetry.jsonl")
        self.assertIsNone(tail.poll())
        self.assertEqual(tail.per_cpu_busy(), [])

    def test_follows_appends_and_tolerates_partial_line(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "telemetry.jsonl")
            with open(path, "w") as fh:
                fh.write('{"ts_ms": 1, "cpu": {"per_cpu_busy_pct": [1.0, 2.0]}}\n')
                fh.write('{"ts_ms": 2, "cpu": {"per_')  # partial last line
            tail = TelemetryTail(path)
            sample = tail.poll()
            self.assertEqual(sample["ts_ms"], 1)
            self.assertEqual(tail.per_cpu_busy(), [1.0, 2.0])
            with open(path, "a") as fh:
                fh.write('cpu_busy_pct": [9.0]}}\n')
            sample = tail.poll()
            self.assertEqual(sample["ts_ms"], 2)
            self.assertEqual(tail.per_cpu_busy(), [9.0])

    def test_malformed_lines_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "telemetry.jsonl")
            with open(path, "w") as fh:
                fh.write("not json\n")
                fh.write('{"ts_ms": 5}\n')
                fh.write("[1, 2]\n")
            tail = TelemetryTail(path)
            self.assertEqual(tail.poll(), {"ts_ms": 5})


if __name__ == "__main__":
    unittest.main()
