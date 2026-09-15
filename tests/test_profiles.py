import os
import unittest

from controller.profiles import load_config, render_argv
from util import REPO_ROOT

CONFIG_PATH = os.path.join(REPO_ROOT, "config", "ebpf-telem.toml")


class ProfilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(CONFIG_PATH)

    def test_config_loads(self):
        self.assertEqual(self.cfg.shm_path, "/dev/shm/ebpf-telem-state")
        self.assertEqual(self.cfg.shm_poll_ms, 100)
        self.assertEqual(self.cfg.proxy_listen_port, 8100)
        self.assertTrue(self.cfg.proxy_enabled)
        # exact set would break on purpose when the config gains a profile;
        # require the three core profiles to exist and be well-formed
        self.assertLessEqual({"full", "reduced", "lowpower"},
                             set(self.cfg.profiles))
        for name, p in self.cfg.profiles.items():
            self.assertTrue(p.port, f"profile {name} missing port")
            self.assertTrue(p.args, f"profile {name} missing args")
        # every state must map to a profile that exists
        for state, pname in self.cfg.policy["state_profile"].items():
            self.assertIn(pname, self.cfg.profiles,
                          f"state {state} maps to unknown profile {pname}")

    def test_argv_full_exact(self):
        argv = render_argv(self.cfg, self.cfg.profiles["full"])
        self.assertEqual(argv, [
            "llama.cpp/build/bin/llama-server",
            "-m", "qwen2.5-0.5b-instruct-q8_0.gguf",
            "--port", "8110",
            "-ngl", "999", "-fa", "on", "-c", "2048",
            "-t", "4", "-b", "512", "-ub", "512",
        ])

    def test_argv_reduced_exact(self):
        argv = render_argv(self.cfg, self.cfg.profiles["reduced"])
        self.assertEqual(argv, [
            "llama.cpp/build/bin/llama-server",
            "-m", "qwen2.5-0.5b-instruct-q8_0.gguf",
            "--port", "8111",
            "-ngl", "8", "-fa", "on", "-c", "1024",
            "-t", "4", "-b", "256", "-ub", "256",
        ])

    def test_argv_lowpower_exact(self):
        argv = render_argv(self.cfg, self.cfg.profiles["lowpower"])
        self.assertEqual(argv, [
            "llama.cpp/build/bin/llama-server",
            "-m", "qwen2.5-0.5b-instruct-q8_0.gguf",
            "--port", "8112",
            "-ngl", "4", "-fa", "on", "-c", "1024",
            "-t", "2", "-b", "128", "-ub", "128",
        ])


if __name__ == "__main__":
    unittest.main()
