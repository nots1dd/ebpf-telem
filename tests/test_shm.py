import os
import subprocess
import sys
import tempfile
import unittest

from controller.shm_reader import StateReader
from controller.shm_writer import write_state
from util import REPO_ROOT


class StateReaderWriterTest(unittest.TestCase):
    def test_missing_file_reads_zero(self):
        reader = StateReader("/dev/shm/ebpf-telem-test-nonexistent-xyz")
        self.assertEqual(reader.read(), 0)
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(StateReader(os.path.join(td, "nope")).read(), 0)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state")
            reader = StateReader(path)
            self.assertEqual(reader.read(), 0)
            for state in range(5):
                write_state(path, state)
                self.assertEqual(reader.read(), state)

    def test_writer_cli_state(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state")
            subprocess.run(
                [sys.executable, "-m", "controller.shm_writer",
                 "--shm-path", path, "--state", "3"],
                cwd=REPO_ROOT, check=True,
            )
            self.assertEqual(StateReader(path).read(), 3)

    def test_writer_cli_script(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state")
            script = os.path.join(td, "script.txt")
            with open(script, "w") as fh:
                fh.write("# comment\n1 20\n\n4 20\n")
            subprocess.run(
                [sys.executable, "-m", "controller.shm_writer",
                 "--shm-path", path, "--script", script],
                cwd=REPO_ROOT, check=True,
            )
            self.assertEqual(StateReader(path).read(), 4)


if __name__ == "__main__":
    unittest.main()
