# SPDX-License-Identifier: MIT
import argparse
import os
import pwd
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import rocket_session as rs


class Board:
    """A fake /sys and /proc. The NPU clock follows the limits like the real driver."""

    def __init__(self, root):
        self.root = root
        for i, governor in ((0, "schedutil"), (4, "ondemand"), (6, "schedutil")):
            self.put(f"cpufreq/policy{i}/scaling_governor", governor)
        self.put("npu/available_frequencies", "200000000 1000000000")
        for name in ("min_freq", "max_freq", "cur_freq"):
            self.put(f"npu/{name}", "200000000")
        self.put("module/parameters/rocket_batch_submit", "1")
        self.put("thermal/thermal_zone0/temp", "45000")
        self.put("proc/meminfo", "MemTotal: 24000000 kB\nMemAvailable: 16000000 kB")
        self.put("proc/interrupts", "\n".join(f" {n}: 0 0 GICv3 142 Level {c}" for n, c in zip((80, 81, 82), rs.CORES)))
        for n in (80, 81, 82):
            self.put(f"proc/irq/{n}/smp_affinity_list", "0-7")
        self.put("accel0", "")
        self.put("latency", "")
        self.put("lock", "")

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")

    def get(self, name):
        return (self.root / name).read_text().strip()

    def patches(self):
        r = self.root
        return mock.patch.multiple(rs, DEVFREQ=r / "npu", MODULE=r / "module", CPU=r / "cpufreq", PROC=r / "proc",
                                   THERMAL=r / "thermal", DEVICE=r / "accel0", LATENCY=r / "latency",
                                   LOCK=r / "lock", stop_signals=[])


class SessionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.board = Board(Path(folder.name))
        patches = self.board.patches()
        patches.start()
        self.addCleanup(patches.stop)
        write = rs.write

        def follow(path, value):
            write(path, value)
            if path.parent.name == "npu":
                self.board.put("npu/cur_freq", self.board.get("npu/min_freq"))
        for target, new in (("write", follow), ("time.sleep", lambda s: None)):
            p = mock.patch(f"rocket_session.{target}", new)
            p.start()
            self.addCleanup(p.stop)
        self.args = argparse.Namespace(binary=Path("/engine"), model=Path("/model"), tune_cache=Path("/cache"), port=8080,
                                       draft=0, head_candidates=256, hours=1, max_celsius=80, min_mib=2048, validate_ids=False)
        self.account = pwd.getpwuid(os.getuid())

    def run_session(self, during=None, returncode=0):
        seen = {}

        class Worker:
            def __init__(self, command, **options):
                seen.update(command=command, options=options, signals=[], governor=[
                    board.get(f"cpufreq/policy{i}/scaling_governor") for i in (0, 4, 6)],
                    irq=board.get("proc/irq/81/smp_affinity_list"), clock=board.get("npu/cur_freq"))
                self.polls, self.returncode = 0, None

            def poll(self):
                self.polls += 1
                if during and self.polls == 1:
                    during()
                if self.polls > 3:
                    self.returncode = returncode
                return self.returncode

            def send_signal(self, sig):
                seen["signals"].append(sig)

            def wait(self, seconds):
                self.polls, self.returncode = 9, -signal.SIGINT
        board, real = self.board, os.open
        log = tempfile.TemporaryFile()
        self.addCleanup(log.close)
        with mock.patch.object(subprocess, "Popen", Worker), \
                mock.patch.object(rs, "kernel_faults", lambda fd: seen.get("fault")), \
                mock.patch.object(os, "open", lambda p, *a: os.dup(log.fileno()) if p == "/dev/kmsg" else real(p, *a)):
            self.seen = seen
            return rs.session(self.args, self.account)

    def assert_restored(self):
        self.assertEqual([self.board.get(f"cpufreq/policy{i}/scaling_governor") for i in (0, 4, 6)],
                         ["schedutil", "ondemand", "schedutil"])
        self.assertEqual(self.board.get("proc/irq/81/smp_affinity_list"), "0-7")
        self.assertEqual([self.board.get(f"npu/{n}_freq") for n in ("min", "max", "cur")], ["200000000"] * 3)

    def test_prepares_runs_unprivileged_and_restores(self):
        self.assertEqual(self.run_session(returncode=3), 3)
        self.assertEqual((self.seen["governor"], self.seen["irq"], self.seen["clock"]),
                         (["performance"] * 3, "7", "1000000000"))
        options = self.seen["options"]
        self.assertEqual((options["user"], options["group"]), (self.account.pw_uid, self.account.pw_gid))
        self.assertEqual(options["env"]["RK_CPU_LATENCY_FD"], str(options["pass_fds"][0]))
        self.assertEqual(options["env"]["N4O_FP16_FRAME"], "0")
        self.assertEqual(options["env"]["RK_HEAD_CANDIDATES"], "256")
        self.assertNotIn("RK_VALIDATE_IDS", options["env"])
        self.assertEqual(self.seen["command"][-2:], ["--draft", "0"])
        self.assert_restored()

    def test_turns_on_batches_in_a_driver_loaded_at_boot(self):
        self.board.put("module/parameters/rocket_batch_submit", "0")
        self.run_session()
        self.assertEqual(self.board.get("module/parameters/rocket_batch_submit"), "1")

    def test_draft_leaves_its_variables_to_the_launcher(self):
        self.args.draft = 1
        self.run_session()
        self.assertNotIn("N4O_FP16_FRAME", self.seen["options"]["env"])

    def test_heat_and_low_memory_stop_the_worker(self):
        for name, text, message in (("thermal/thermal_zone0/temp", "80000", "temperature"),
                                    ("proc/meminfo", "MemAvailable: 1000000 kB", "memory")):
            before = self.board.get(name)
            with self.subTest(name), self.assertRaisesRegex(rs.Stop, message):
                self.run_session(during=lambda: self.board.put(name, text))
            self.assertEqual(self.seen["signals"], [signal.SIGINT])
            self.assert_restored()
            self.board.put(name, before)

    def test_kernel_fault_stops_the_worker(self):
        with self.assertRaisesRegex(rs.Stop, "kernel: job timed out"):
            self.run_session(during=lambda: self.seen.update(fault="kernel: job timed out"))
        self.assert_restored()

    def test_a_signal_ends_the_worker_and_restores(self):
        self.assertEqual(self.run_session(during=lambda: rs.stop_signals.append(signal.SIGHUP), returncode=1), 0)
        self.assertEqual(self.seen["signals"], [signal.SIGINT])
        self.assert_restored()

    def test_a_second_session_touches_nothing(self):
        def second():
            with self.assertRaisesRegex(rs.Stop, "another NPU session"):
                rs.session(self.args, self.account)
            self.seen["clock during"] = self.board.get("npu/cur_freq")
        self.run_session(during=second)
        self.assertEqual(self.seen["clock during"], "1000000000")
        self.assert_restored()

    def test_real_signals_cannot_cut_the_clean_up_short(self):
        code = """if 1:
            import os, signal, sys, time
            import rocket_session as rs
            def session(args, account):
                try:
                    print("up", flush=True)
                    while not rs.stop_signals:
                        time.sleep(.01)
                finally:
                    for number in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
                        os.kill(os.getpid(), number)
                    time.sleep(.05)
                    print("restored", flush=True)
                return 0
            rs.session = session
            os.geteuid = lambda: 0
            sys.argv = ["x", "--user", "nobody", "--binary", sys.executable, "--model", "/", "--tune-cache", "/"]
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # what a shell does to a background job
            sys.exit(rs.main())"""
        for number in (signal.SIGINT, signal.SIGHUP):
            with subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, text=True,
                                  cwd=Path(__file__).parent) as tool:
                self.assertEqual(tool.stdout.readline(), "up\n")
                tool.send_signal(number)
                self.assertEqual((tool.stdout.read(), tool.wait(10)), ("restored\n", 0))

    def test_refuses_other_drivers_and_device_trees(self):
        self.board.put("npu/available_frequencies", "200000000")
        with self.assertRaisesRegex(rs.Stop, "1 GHz"):
            self.run_session()
        (self.board.root / "module/parameters/rocket_batch_submit").unlink()
        with self.assertRaisesRegex(rs.Stop, "kernel/patches"):
            self.run_session()

    def test_reads_kernel_faults_after_the_cursor(self):
        out, into = os.pipe()
        self.addCleanup(os.close, out)
        os.set_blocking(out, False)
        for line, expected in (("6,1,2,-;usb 1-1: new device\n", None),
                               ("3,2,3,-;rocket fdab0000.npu: NPU job timed out\n",
                                "kernel: rocket fdab0000.npu: NPU job timed out")):
            os.write(into, line.encode())
            self.assertEqual(rs.kernel_faults(out), expected)
        os.close(into)


if __name__ == "__main__":
    unittest.main()
