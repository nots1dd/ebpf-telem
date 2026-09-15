import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from controller.governor import (
    CPUGovernor,
    ProcInfo,
    ancestor_pids,
    full_mask,
    least_loaded_cores,
    parse_sibling_list,
    read_topology,
    select_contain_candidates,
)


class ParseTest(unittest.TestCase):
    def test_parse_sibling_list(self):
        self.assertEqual(parse_sibling_list("0"), {0})
        self.assertEqual(parse_sibling_list("0-3"), {0, 1, 2, 3})
        self.assertEqual(parse_sibling_list("0,4"), {0, 4})
        self.assertEqual(parse_sibling_list("0-1,4-5"), {0, 1, 4, 5})


class CoreSelectionTest(unittest.TestCase):
    def setUp(self):
        self.cores = [{0, 4}, {1, 5}, {2, 6}, {3, 7}]

    def test_least_loaded_two_cores(self):
        busy = [90.0, 80.0, 10.0, 20.0, 85.0, 75.0, 5.0, 15.0]
        self.assertEqual(
            least_loaded_cores(self.cores, busy, 2), [2, 3, 6, 7]
        )

    def test_least_loaded_one_core(self):
        busy = [90.0, 80.0, 10.0, 20.0, 85.0, 75.0, 5.0, 15.0]
        self.assertEqual(least_loaded_cores(self.cores, busy, 1), [2, 6])

    def test_missing_busy_entries_count_as_idle(self):
        self.assertEqual(least_loaded_cores(self.cores, [], 1), [0, 4])

    def test_none_busy_entries_ignored(self):
        busy = [None, 80.0, 10.0, 20.0, 85.0, None, 5.0, 15.0]
        self.assertEqual(
            least_loaded_cores(self.cores, busy, 2), [2, 3, 6, 7]
        )

    def test_zero_cores(self):
        self.assertEqual(least_loaded_cores(self.cores, [1.0] * 8, 0), [])


class TopologyTest(unittest.TestCase):
    def test_missing_sysfs_root_falls_back_to_one_logical_per_core(self):
        with tempfile.TemporaryDirectory() as td:
            cores = read_topology(td)
        n = os.cpu_count() or 1
        self.assertEqual(len(cores), n)
        self.assertTrue(all(len(c) == 1) for c in cores)

    def test_fake_sysfs_topology(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for cpu, siblings in [(0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")]:
                topo = root / f"cpu{cpu}" / "topology"
                topo.mkdir(parents=True)
                (topo / "thread_siblings_list").write_text(siblings)
            cores = read_topology(td)
        self.assertEqual(sorted(map(sorted, cores)), [[0, 2], [1, 3]])

    def test_full_mask(self):
        self.assertEqual(full_mask(), set(range(os.cpu_count() or 1)))


class ContainSelectionTest(unittest.TestCase):
    PROCS = [
        ProcInfo(100, uid=1000, kernel_thread=False, cpu_pct=95.0),
        ProcInfo(101, uid=1000, kernel_thread=False, cpu_pct=10.0),
        ProcInfo(102, uid=1000, kernel_thread=False, cpu_pct=80.0),
        ProcInfo(103, uid=0, kernel_thread=False, cpu_pct=99.0),
        ProcInfo(104, uid=1000, kernel_thread=True, cpu_pct=99.0),
        ProcInfo(1, uid=0, kernel_thread=False, cpu_pct=99.0),
        ProcInfo(105, uid=1000, kernel_thread=False, cpu_pct=50.0),
    ]

    def select(self, protected=(), threshold=50.0):
        return select_contain_candidates(
            self.PROCS, self_uid=1000, protected=protected,
            threshold_pct=threshold,
        )

    def test_only_same_uid_hogs_above_threshold(self):
        self.assertEqual(self.select(protected={102}), [100])

    def test_threshold_is_strictly_greater(self):
        self.assertNotIn(105, self.select(threshold=50.0))
        self.assertIn(105, self.select(protected={102}, threshold=49.9))

    def test_pid1_and_kernel_threads_and_other_users_never_selected(self):
        selected = self.select(protected={102}, threshold=0.0)
        self.assertNotIn(1, selected)
        self.assertNotIn(103, selected)
        self.assertNotIn(104, selected)
        self.assertIn(100, selected)
        self.assertIn(101, selected)

    def test_empty_input(self):
        self.assertEqual(
            select_contain_candidates([], self_uid=1000, protected=set(),
                                      threshold_pct=50.0),
            [],
        )


class AncestorPidsTest(unittest.TestCase):
    def test_chain_includes_self_parent_and_pid1(self):
        chain = ancestor_pids()
        self.assertIn(os.getpid(), chain)
        self.assertIn(os.getppid(), chain)
        self.assertIn(1, chain)

    def test_vanished_pid_tolerated(self):
        chain = ancestor_pids(pid=99999999)
        self.assertEqual(chain, {99999999})

    def test_governor_snapshots_ancestors_at_construction(self):
        gov = CPUGovernor(1)
        self.assertIn(os.getppid(), gov.ancestors)
        self.assertIn(os.getpid(), gov.ancestors)

    def test_ancestors_excluded_from_selection(self):
        procs = [ProcInfo(os.getppid(), uid=os.geteuid(), kernel_thread=False,
                          cpu_pct=99.0)]
        selected = select_contain_candidates(
            procs, self_uid=os.geteuid(), protected=ancestor_pids(),
            threshold_pct=50.0,
        )
        self.assertEqual(selected, [])


class ContainRealProcessTest(unittest.TestCase):
    def setUp(self):
        if set(os.sched_getaffinity(0)) != full_mask() or len(full_mask()) < 2:
            self.skipTest("needs an unrestricted multi-CPU affinity mask")
        self.child = subprocess.Popen(
            ["yes"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.gov = CPUGovernor(1, contain_cpu_pct=50.0, contain_window_s=0.3)
        self.reserved = sorted(full_mask())[:1]

    def tearDown(self):
        self.gov.restore(None)
        self.child.kill()
        self.child.wait(timeout=5)

    def test_contain_busy_child_and_restore(self):
        expected = full_mask() - set(self.reserved)
        contained = self.gov.contain(self.reserved, protected=set())
        self.assertIn(self.child.pid, contained)
        self.assertEqual(set(os.sched_getaffinity(self.child.pid)), expected)
        self.assertEqual(self.gov.contained_pids(), sorted(contained))
        self.assertNotIn(self.child.pid,
                         self.gov.contain(self.reserved, protected=set()),
                         "must not re-contain a process already contained")
        self.gov.restore(None)
        self.assertEqual(set(os.sched_getaffinity(self.child.pid)), full_mask())
        self.assertEqual(self.gov.contained_pids(), [])

    def test_protected_child_not_contained(self):
        contained = self.gov.contain(self.reserved,
                                     protected={self.child.pid})
        self.assertNotIn(self.child.pid, contained)
        self.assertEqual(set(os.sched_getaffinity(self.child.pid)), full_mask())

    def test_exited_process_tolerated_on_restore(self):
        contained = self.gov.contain(self.reserved, protected=set())
        self.assertIn(self.child.pid, contained)
        self.child.kill()
        self.child.wait(timeout=5)
        self.gov.restore(None)
        self.assertEqual(self.gov.contained_pids(), [])

    def test_dry_run_selects_without_touching(self):
        would = self.gov.contain(self.reserved, protected=set(), dry_run=True)
        self.assertIn(self.child.pid, would)
        self.assertEqual(set(os.sched_getaffinity(self.child.pid)), full_mask())
        self.assertEqual(self.gov.contained_pids(), [])


if __name__ == "__main__":
    unittest.main()
