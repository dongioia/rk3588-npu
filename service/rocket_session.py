#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare the RK3588 NPU, run the service on it as a normal user, and put the board back.

Run as root. It loads the patched Rocket driver, fixes the CPU and NPU clocks,
hands /dev/cpu_dma_latency to the worker and stops it on heat, low memory, a
kernel fault or the end of the session. The server listens on 127.0.0.1 only.
"""
import argparse
import fcntl
import os
import pwd
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

LAUNCHER = Path(__file__).resolve().with_name("run_server.py")
DEVFREQ = Path("/sys/class/devfreq/fdab0000.npu")
MODULE = Path("/sys/module/rocket")
CPU = Path("/sys/devices/system/cpu/cpufreq")
THERMAL = Path("/sys/class/thermal")
PROC = Path("/proc")
DEVICE = Path("/dev/accel/accel0")
LATENCY = Path("/dev/cpu_dma_latency")
LOCK = Path("/run/rk3588-npu-session.lock")
CORES = ("fdab0000.npu", "fdac0000.npu", "fdad0000.npu")
FULL, PARKED = 1_000_000_000, 200_000_000
FAULT = re.compile(r"(rocket|iommu|npu).*(fault|timed out|timeout|failed)|Oops|SError|BUG:", re.I)
# The settings I used for every published measurement of the service. The output head has its own option.
ENGINE = dict(
    RK_NPU_S02_BACKEND="adapter", RK_NPU_ROCKET_MODE="T1", RK_NPU_ROCKET_PROFILE="0",
    V10_GQA_FAST="1", V10_GQA_FAST_ROWS="1", V10_PREFILL_ROCKET="1", V10_N2_MASTER="1", V10_N4_PROBE="0",
    RK_NPU_ATTN_LUT_EXP="0", RK_NPU_ATTN_PIPELINE="0", N4G_ROCKET="1", N4G_TIMING="1", N4I_DECODE="1",
    N4I_RSS_CAP_KIB="16777216", N4J_PROFILE="0", N4N_PROFILE="0", RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4")


stop_signals = []  # filled by the handlers in main(), so that no signal can cut the clean-up short


class Stop(RuntimeError):
    """A reason to end the session, already worded for the user."""


def read(path):
    return path.read_text().strip()


def write(path, value):
    if read(path) != str(value):
        path.write_text(f"{value}\n")
    if read(path) != str(value):
        raise Stop(f"{path} did not accept {value}")


def irq_files():
    """smp_affinity_list of each NPU core's interrupt."""
    found = {}
    for line in (PROC / "interrupts").read_text().splitlines():
        cols = line.split()
        if cols and cols[-1] in CORES:
            found[cols[-1]] = PROC / "irq" / cols[0].rstrip(":") / "smp_affinity_list"
    if set(found) != set(CORES):
        raise Stop("expected one interrupt for each of the three NPU cores")
    return list(found.values())


def load_driver():
    if not MODULE.exists():
        subprocess.run(["modprobe", "rocket", "rocket_batch_submit=1"], check=True, timeout=30)
    switch = MODULE / "parameters/rocket_batch_submit"
    if not switch.exists():
        raise Stop("this Rocket driver has no batch submission: boot a kernel with the patches in kernel/patches")
    write(switch, 1)  # the driver may have been loaded at boot without the option
    for path in (DEVICE, DEVFREQ / "max_freq"):
        if not path.exists():
            raise Stop(f"missing {path}")
    if str(FULL) not in read(DEVFREQ / "available_frequencies").split():
        raise Stop("the NPU has no 1 GHz operating point: use the patched device tree")


def npu_clock(rate):
    # Raise the ceiling first when going up, lower the floor first when going down.
    names = ("max_freq", "min_freq") if rate == FULL else ("min_freq", "max_freq")
    for name in names:
        write(DEVFREQ / name, rate)
    for _ in range(30):
        if read(DEVFREQ / "cur_freq") == str(rate):
            return
        time.sleep(.1)
    raise Stop(f"the NPU clock did not reach {rate} Hz")


def health(max_celsius, min_mib):
    """Return why the session must end, or None."""
    hot = max(int(read(p)) for p in THERMAL.glob("thermal_zone*/temp")) / 1000
    if hot >= max_celsius:
        return f"temperature {hot:.0f} C"
    free = int(re.search(r"^MemAvailable:\s+(\d+)", (PROC / "meminfo").read_text(), re.M)[1]) // 1024
    return f"only {free} MiB of memory left" if free < min_mib else None


def kernel_faults(log):
    """New kernel messages that report an NPU or memory fault."""
    while True:
        try:
            message = os.read(log, 8192).decode(errors="replace")
        except BlockingIOError:
            return None
        except BrokenPipeError:  # the ring buffer overtook this reader
            continue
        if FAULT.search(message.split("\n", 1)[0]):
            return "kernel: " + message.split(";", 1)[-1].split("\n", 1)[0]


def environment(args, account, latency):
    env = {k: os.environ[k] for k in ("PATH", "LANG", "OPEN_RKNPU_API_KEY", "RUST_LOG") if k in os.environ}
    env.update(ENGINE, HOME=account.pw_dir, USER=account.pw_name, RK_CPU_LATENCY_FD=str(latency),
               RK_HEAD_CANDIDATES=str(args.head_candidates),
               ROCK_USEFUL_DEADLINE_NS=str(time.monotonic_ns() + int(args.hours * 3600e9)))
    if not args.draft:
        env.update(N4O_FP16_FRAME="0", N4P_W4_PIN="0")
    if args.validate_ids:
        env["RK_VALIDATE_IDS"] = "1"
    return env


def say(message):
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:  # the terminal is gone
        pass


def end(worker):
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if worker.poll() is not None:
            return
        worker.send_signal(sig)
        try:
            worker.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def session(args, account):
    lock = os.open(LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("another NPU session is running") from None
        return run(args, account)
    finally:
        os.close(lock)


def run(args, account):
    load_driver()
    policy = {p: read(p) for p in [*sorted(CPU.glob("policy*/scaling_governor")), *irq_files()]}
    latency = os.open(LATENCY, os.O_RDWR)
    log = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
    os.lseek(log, 0, os.SEEK_END)
    worker = None
    try:
        for path in policy:
            write(path, "performance" if path.name == "scaling_governor" else "7")
        npu_clock(FULL)
        if stop_signals:
            return 0
        command = [sys.executable, "-IB", str(LAUNCHER), "--binary", str(args.binary), "--model", str(args.model),
                   "--tune-cache", str(args.tune_cache), "--port", str(args.port), "--draft", str(args.draft)]
        worker = subprocess.Popen(
            command, env=environment(args, account, latency), pass_fds=(latency,), cwd="/", umask=0o077,
            user=account.pw_uid, group=account.pw_gid, extra_groups=os.getgrouplist(account.pw_name, account.pw_gid))
        until = time.monotonic() + args.hours * 3600 - 30  # before the engine's own deadline
        while worker.poll() is None and not stop_signals:
            reason = health(args.max_celsius, args.min_mib) or kernel_faults(log)
            if reason or time.monotonic() >= until:
                raise Stop(reason or "session time is over")
            time.sleep(1)
        return 0 if stop_signals else worker.returncode
    finally:
        if worker:
            end(worker)
        os.close(latency)
        os.close(log)
        problems = []
        for step in [lambda: npu_clock(PARKED), *(lambda p=p, v=v: write(p, v) for p, v in policy.items())]:
            try:
                step()
            except (OSError, Stop) as err:
                problems.append(str(err))
        say("NPU parked at 200 MHz, CPU policy restored" if not problems else
            "Not restored, reboot the board: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="unprivileged account that runs the server")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tune-cache", required=True, type=Path)
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--draft", default=0, type=int, choices=(0, 1))
    parser.add_argument("--head-candidates", default=256, type=int, metavar="N",
                        help="rank the vocabulary with 4-bit weights and rescore the best N tokens in 8 bits; "
                             "64 to 2048, or 0 for the 8-bit head on the NPU (default: 256)")
    parser.add_argument("--hours", default=8, type=float, help="session length (default: 8)")
    parser.add_argument("--max-celsius", default=80, type=float)
    parser.add_argument("--min-mib", default=2048, type=int, help="stop below this much available memory")
    parser.add_argument("--validate-ids", action="store_true",
                        help="log generated token IDs, for reference checks only")
    args = parser.parse_args()
    try:
        account = pwd.getpwnam(args.user)
    except KeyError:
        parser.error("unknown user")
    if os.geteuid() != 0 or account.pw_uid == 0:
        parser.error("run this as root and name an unprivileged user")
    if args.head_candidates and not 64 <= args.head_candidates <= 2048:
        parser.error("head candidates must be 0 or 64 to 2048")
    if not 0 < args.hours <= 168:
        parser.error("hours must be above 0 and at most 168")
    args.binary, args.model, args.tune_cache = (p.absolute() for p in (args.binary, args.model, args.tune_cache))
    if not args.binary.is_file() or not args.model.is_dir() or not args.tune_cache.is_dir():
        parser.error("check the binary, model and tuning cache paths")
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(number, lambda received, frame: stop_signals.append(received))
    try:
        return session(args, account)
    except (Stop, OSError, subprocess.SubprocessError) as err:
        say(f"Session ended: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
