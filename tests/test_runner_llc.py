import os
import tempfile
import unittest

from benchmarks.runner import parse_telemetry


class ParseTelemetryLlcTest(unittest.TestCase):
    def _write(self, rows):
        td = tempfile.TemporaryDirectory()
        path = os.path.join(td.name, "telemetry.jsonl")
        with open(path, "w") as fh:
            for row in rows:
                fh.write(row + "\n")
        self.addCleanup(td.cleanup)
        return path

    def test_counts_live_llc_rows(self):
        path = self._write([
            '{"ts_ms": 1, "state": 0, "cpu": {"llc_miss_pct": 12.5}}',
            '{"ts_ms": 2, "state": 1, "cpu": {"llc_miss_pct": null}}',
            '{"ts_ms": 3, "state": 1, "cpu": {"llc_miss_pct": 40.0}}',
        ])
        out = parse_telemetry(path)
        self.assertEqual(out["samples"], 3)
        self.assertEqual(out["llc_samples"], 2)
        self.assertEqual(out["transitions"], 1)

    def test_all_null_means_zero_llc_samples(self):
        path = self._write([
            '{"ts_ms": 1, "state": 0, "cpu": {"llc_miss_pct": null}}',
            '{"ts_ms": 2, "state": 0, "cpu": {}}',
        ])
        out = parse_telemetry(path)
        self.assertEqual(out["samples"], 2)
        self.assertEqual(out["llc_samples"], 0)

    def test_missing_file(self):
        out = parse_telemetry("/nonexistent/telemetry.jsonl")
        self.assertEqual(out["samples"], 0)
        self.assertEqual(out["llc_samples"], 0)


if __name__ == "__main__":
    unittest.main()
