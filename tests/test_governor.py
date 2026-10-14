import os
import subprocess
import sys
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
    set_affinity_all_threads,
)
from util import REPO_ROOT, wait_until

CPU_HOG = os.path.join(REPO_ROOT, "benchmarks", "noise", "cpu_hog")

SPINNER = (
    "import threading, time\n"
    "def spin():\n"
    "    while True:\n"
    "        pass\n"
    "for _ in range(3):\n"
    "    threading.Thread(target=spin, daemon=True).start()\n"
    "time.sleep(60)\n"
)


def tids_of(pid: int) -> list[int]:
    return sorted(
        int(e) for e in os.listdir(f"/proc/{pid}/task") if e.isdigit()
    )


def masks_of(pid: int) -> dict[int, set[int]]:
    return {tid: set(os.sched_getaffinity(tid)) for tid in tids_of(pid)}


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


class PerThreadAffinityTest(unittest.TestCase):
    def setUp(self):
        if set(os.sched_getaffinity(0)) != full_mask() or len(full_mask()) < 4:
            self.skipTest("needs an unrestricted multi-CPU affinity mask")

    def test_apply_pins_every_thread(self):
        proc = subprocess.Popen([sys.executable, "-c", SPINNER],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        gov = CPUGovernor(2)
        try:
            self.assertTrue(wait_until(lambda: len(tids_of(proc.pid)) >= 4, 5.0),
                            "spinner threads did not start")
            cpus = gov.apply(proc.pid)
            self.assertTrue(cpus)
            expected = set(cpus)
            for tid, mask in masks_of(proc.pid).items():
                self.assertEqual(mask, expected,
                                 f"thread {tid} not pinned")
            gov.restore(proc.pid)
            for tid, mask in masks_of(proc.pid).items():
                self.assertEqual(mask, full_mask(),
                                 f"thread {tid} not restored")
        finally:
            gov.restore(proc.pid)
            proc.kill()
            proc.wait(timeout=5)

    def test_set_affinity_all_threads_returns_changed_tids(self):
        proc = subprocess.Popen([sys.executable, "-c", SPINNER],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(wait_until(lambda: len(tids_of(proc.pid)) >= 4, 5.0))
            target = {min(full_mask())}
            changed = set_affinity_all_threads(proc.pid, target)
            self.assertEqual(changed, set(tids_of(proc.pid)))
            for mask in masks_of(proc.pid).values():
                self.assertEqual(mask, target)
        finally:
            proc.kill()
            proc.wait(timeout=5)

    def test_set_affinity_all_threads_dead_pid(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=5)
        self.assertEqual(set_affinity_all_threads(proc.pid, full_mask()), set())

    @unittest.skipUnless(os.path.exists(CPU_HOG), "cpu_hog not built")
    def test_contain_restricts_every_hog_thread(self):
        hog = subprocess.Popen(
            [CPU_HOG, "--threads", "4", "--duration", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        gov = CPUGovernor(1, contain_cpu_pct=50.0, contain_window_s=0.3)
        try:
            self.assertTrue(wait_until(lambda: len(tids_of(hog.pid)) >= 5, 5.0),
                            "cpu_hog worker threads did not start")
            reserved = sorted(full_mask())[:1]
            expected = full_mask() - set(reserved)
            contained = gov.contain(reserved, protected=set())
            self.assertIn(hog.pid, contained)
            for tid, mask in masks_of(hog.pid).items():
                self.assertEqual(mask, expected,
                                 f"hog thread {tid} escaped containment")
            gov.restore(None)
            for tid, mask in masks_of(hog.pid).items():
                self.assertEqual(mask, full_mask(),
                                 f"hog thread {tid} not restored")
        finally:
            gov.restore(None)
            hog.terminate()
            hog.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
