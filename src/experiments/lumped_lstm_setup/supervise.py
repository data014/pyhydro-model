"""Train phase 4 (the local runs) unattended: one job after another, restart a crashed one, survive a reboot.

    python -m experiments.lumped_lstm_setup.supervise --smoke            # 1 epoch, seed 1, in phase4_smoke/
    python -m experiments.lumped_lstm_setup.supervise --install-logon    # continue after a reboot, once you log in
    python -m experiments.lumped_lstm_setup.supervise                    # the full training
    python -m experiments.lumped_lstm_setup.supervise --remove-logon

Starting it again is always safe: a lock stops a second supervisor, every run has its own lock, and finished models are
skipped. The jobs: local-llstm with all its seeds, then the two DLSTM runs in turn, one seed each. One at a time, because
two DLSTMs side by side train 17 % fewer sequences per second in total than one alone (RTX 5080). Each job is a process
(`run --phase 4 --one <run> --n-seeds <n>`) that logs to <phase dir>/logs/. A job that crashes is restarted from its last
finished model, at most MAX_RESTARTS times in a row without finishing another model. The PC is
kept awake while this runs (the power settings are not changed). Files in the phase folder:
    status.txt      progress, scores so far, errors; rewritten every minute
    supervisor.log  starts, stops and restarts
    FINISHED.txt    written at the end, when the logon entry is removed too
The logon entry is one .vbs file in the user's Startup folder (a logon task needs administrator rights).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from .local_seeds import DONE, INCOMPLETE, LOCKED, AlreadyRunning, file_lock
from .runs import phase4, run_config

MAX_RESTARTS = 3
POLL_SECONDS, STATUS_SECONDS, RESTART_SECONDS = 5, 60, 60
STARTUP = Path(os.environ.get("APPDATA", ".")) / "Microsoft/Windows/Start Menu/Programs/Startup"
LOGON_ENTRY = "pyhydro_phase4_resume.vbs"
SRC = Path(__file__).resolve().parents[2]
CREATE_NO_WINDOW = 0x08000000


def keep_awake(on=True):
    """Ask Windows not to sleep while this process runs; dropped by itself when the process ends."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def install_logon(smoke=False, folder=STARTUP) -> Path:
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    command = f'"{pythonw}" -m experiments.lumped_lstm_setup.supervise' + (" --smoke" if smoke else "")
    path = Path(folder) / LOGON_ENTRY
    path.write_text("' Continues the pyhydro phase 4 training after a reboot. Removed when the training ends.\n"
                    'Set shell = CreateObject("WScript.Shell")\n'
                    f'shell.CurrentDirectory = "{SRC}"\n'
                    f'shell.Run "{command.replace(chr(34), chr(34) * 2)}", 0, False\n', encoding="utf-16")
    return path


def remove_logon(folder=STARTUP) -> bool:
    path = Path(folder) / LOGON_ENTRY
    existed = path.exists()
    path.unlink(missing_ok=True)
    return existed


class Job:
    """The first `n_seeds` seeds of one run, and its process."""

    def __init__(self, spec, n_seeds, smoke, logs):
        self.name, self.n_seeds, self.smoke, self.log = spec.name, n_seeds, smoke, logs / f"{spec.name}.log"
        self.label = f"{spec.name} up to seed number {n_seeds}"
        self.cfg = run_config(spec, smoke=smoke)
        self.proc, self.state, self.not_before = None, "waiting", 0.0
        self.crashes, self.n_done_at_crash = 0, -1

    def n_done(self) -> int:
        return len(list((self.cfg.run_dir / "predictions").glob("*_s*.npz")))

    def n_total(self):
        path = self.cfg.run_dir / "selected_gauges.csv"
        return len(pd.read_csv(path)) * len(self.cfg.seeds) if path.exists() else None

    def start(self):
        cmd = [sys.executable.replace("pythonw.exe", "python.exe"), "-u", "-m", "experiments.lumped_lstm_setup.run",
               "--phase", "4", "--one", self.name, "--n-seeds", str(self.n_seeds), *(["--smoke"] if self.smoke else [])]
        env = {**os.environ, "FOR_DISABLE_CONSOLE_CTRL_HANDLER": "1", "PYTHONIOENCODING": "utf-8"}
        with open(self.log, "a", encoding="utf-8") as log:
            log.write(f"\n##### started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.flush()
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=SRC,
                                         env=env, creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.state = "running"

    def poll(self, say):
        """Update the state after the process ended."""
        code = self.proc.poll()
        if code is None:
            return
        self.proc = None
        if code in (DONE, INCOMPLETE):
            self.state = "finished" if code == DONE else "finished, some models failed twice"
        elif code == LOCKED:                       # a process of an earlier supervisor still trains it: look again later
            self.state, self.not_before = "waiting", time.time() + RESTART_SECONDS
            return
        else:
            n = self.n_done()
            self.crashes = 1 if n > self.n_done_at_crash else self.crashes + 1
            self.n_done_at_crash = n
            if self.crashes > MAX_RESTARTS:
                self.state = f"given up after {MAX_RESTARTS} restarts without progress"
            else:
                self.state, self.not_before = "waiting", time.time() + RESTART_SECONDS * self.crashes
        say(f"{self.label}: exit code {code} -> {self.state}")

    @property
    def over(self) -> bool:
        return self.state.startswith(("finished", "given up"))


def make_jobs(smoke, logs) -> list:
    """local-llstm first (short), then the DLSTM runs in turn, so that both have the same seeds at any time."""
    lumped = [s for s in phase4() if s.approach == "local-lumped"]
    discretized = [s for s in phase4() if s.approach == "local-discretized"]
    n_seeds = {s.name: 1 if smoke else len(s.seeds) for s in phase4()}
    jobs = [Job(s, n_seeds[s.name], smoke, logs) for s in lumped]
    for n in range(1, max(n_seeds[s.name] for s in discretized) + 1):
        jobs += [Job(s, n, smoke, logs) for s in discretized if n <= n_seeds[s.name]]
    return jobs


def status_text(jobs) -> str:
    lines = [f"phase 4, {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines += [f"{j.label}: {j.state}" + (f", restarts in a row: {j.crashes}" if j.crashes else "") for j in jobs] + [""]
    for r in {j.name: j for j in jobs}.values():
        lines.append(f"{r.name}: {r.n_done()} of {r.n_total() or '?'} models")
        try:
            scores = pd.read_csv(r.cfg.run_dir / "scores_by_seed.csv")
            for _, s in scores.iterrows():
                lines.append(f"    seed {s['seed']}: test median NSE {s['test_nse']:.3f}, MAE {s['test_mae']:.1f}, "
                             f"PBIAS {s['test_pbias']:+.1f} % ({s['gauges']}/{s['of']} gauges); ensemble of "
                             f"{s['ens_seeds']}: NSE {s['ens_test_nse']:.3f}")
        except (OSError, ValueError, KeyError):
            pass
        try:
            for _, e in pd.read_csv(r.cfg.run_dir / "errors.csv").tail(5).iterrows():
                lines.append(f"    ERROR {e['time']} {e['Gauge_ID']} seed {e['seed']}: {e['error']}")
        except (OSError, ValueError, KeyError):
            pass
    return "\n".join(lines) + "\n"


def write_text(path, text):
    """Replace `path`; skip this time if another program has it open."""
    partial = Path(path).with_suffix(".partial")
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        pass


def supervise(smoke=False) -> int:
    specs = phase4()
    phase_dir = run_config(specs[0], smoke=smoke).run_dir.parent
    logs = phase_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def say(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        with open(phase_dir / "supervisor.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if sys.stdout:                                               # None under pythonw
            print(line, flush=True)

    try:
        with file_lock(phase_dir / "supervisor.lock"):
            say(f"supervisor started, process {os.getpid()}")
            keep_awake()
            jobs, last_status = make_jobs(smoke, logs), 0.0
            while job := next((j for j in jobs if not j.over), None):
                if job.proc is not None:
                    job.poll(say)
                elif time.time() >= job.not_before:
                    job.start()
                    say(f"{job.label}: started, process {job.proc.pid}")
                if time.time() - last_status > STATUS_SECONDS:
                    write_text(phase_dir / "status.txt", status_text(jobs))
                    last_status = time.time()
                time.sleep(POLL_SECONDS)
            write_text(phase_dir / "status.txt", status_text(jobs))
            write_text(phase_dir / "FINISHED.txt", status_text(jobs))
            say("all jobs over: " + "; ".join(f"{j.label}: {j.state}" for j in jobs))
            if remove_logon():
                say("logon entry removed")
            keep_awake(False)
            return 0 if all(j.state == "finished" for j in jobs) else 1
    except AlreadyRunning:
        say("another supervisor is running: nothing to do")
        return LOCKED


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="1 epoch, seed 1, in phase4_smoke/")
    p.add_argument("--install-logon", action="store_true", help="continue after a reboot, once you log in; then exit")
    p.add_argument("--remove-logon", action="store_true", help="remove that entry; then exit")
    args = p.parse_args(argv)
    if args.install_logon:
        print(f"logon entry -> {install_logon(args.smoke)}")
        return 0
    if args.remove_logon:
        print("logon entry removed" if remove_logon() else "there was no logon entry")
        return 0
    return supervise(args.smoke)


if __name__ == "__main__":
    sys.exit(main())
