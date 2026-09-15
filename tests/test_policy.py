import unittest

from controller.policy import AntiChurn, plan_for_state

POLICY = {
    "state_profile": {
        "HEALTHY": "full",
        "CPU_CONTENTION": "full",
        "VRAM_PRESSURE": "reduced",
        "GPU_COMPUTE_CONTENDED": "full",
        "THERMAL_THROTTLED": "lowpower",
    },
    "admission": {
        "HEALTHY": -1,
        "CPU_CONTENTION": -1,
        "VRAM_PRESSURE": 2,
        "GPU_COMPUTE_CONTENDED": 1,
        "THERMAL_THROTTLED": 2,
    },
    "cpu_governor_enabled": True,
    "cpu_governor_cores": 2,
}


class PolicyTest(unittest.TestCase):
    def test_mapping_all_five_states(self):
        expected = {
            0: ("full", -1, False),
            1: ("full", -1, True),
            2: ("reduced", 2, False),
            3: ("full", 1, False),
            4: ("lowpower", 2, False),
        }
        for state, (profile, admission, governor) in expected.items():
            with self.subTest(state=state):
                plan = plan_for_state(state, POLICY)
                self.assertEqual(plan.profile, profile)
                self.assertEqual(plan.admission, admission)
                self.assertEqual(plan.governor, governor)

    def test_governor_disabled_by_config(self):
        policy = dict(POLICY, cpu_governor_enabled=False)
        self.assertFalse(plan_for_state(1, policy).governor)

    def test_anti_churn(self):
        ac = AntiChurn(1.0)
        self.assertTrue(ac.allow(now=100.0))
        self.assertFalse(ac.allow(now=100.5))
        self.assertFalse(ac.allow(now=100.99))
        self.assertTrue(ac.allow(now=101.0))

    def test_anti_churn_zero_interval(self):
        ac = AntiChurn(0.0)
        self.assertTrue(ac.allow(now=1.0))
        self.assertTrue(ac.allow(now=1.0))


if __name__ == "__main__":
    unittest.main()
