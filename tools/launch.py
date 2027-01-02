"""Detach one Molab job per dataset/run ID. Only tail runs in the foreground."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def acquire(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def follow(command, log, *, tail_only=False):
    if not shutil.which("tail"):
        raise SystemExit("GNU tail is required for live logs.")
    if tail_only and not log.is_file():
        raise SystemExit(f"No session log yet: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    process = None
    print("Live log:", log, flush=True)
    lock_path = log.with_suffix(".lock")
    with lock_path.open("a") as lock:
        if not tail_only and acquire(lock):
            with log.open("ab") as output:
                output.write(
                    time.strftime(
                        "\n--- MARCO %Y-%m-%d %H:%M:%S UTC ---\n", time.gmtime()
                    ).encode()
                )
                output.flush()
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(lock.fileno(),),
                )
            print(f"Background job started (PID {process.pid}).", flush=True)
        elif not tail_only:
            print("Job already running. Reattaching to its log.", flush=True)

    # The worker holds the lock after the launcher closes its descriptor.
    # Ctrl+C goes to the viewer's process group, never the detached job.
    print("tail -n 50 -F | Ctrl+C stops only this viewer.", flush=True)
    args = ["tail", "-n", "50", "-F", "-s", "0.2"]
    if process:
        args.append(f"--pid={process.pid}")
    viewer = subprocess.Popen([*args, str(log)])
    try:
        with lock_path.open("a") as probe:
            while viewer.poll() is None:
                if process is not None:
                    # Reap the child so GNU tail sees its PID disappear and drains the file.
                    process.poll()
                elif acquire(probe):
                    fcntl.flock(probe, fcntl.LOCK_UN)
                    # Another terminal started this worker. Its PID may no longer be
                    # available, so wait for the last tail poll after its lock releases.
                    time.sleep(0.5)
                    return 0
                time.sleep(0.2)
        if process is not None and process.poll() is not None:
            return process.returncode
        return viewer.returncode
    finally:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait()


if __name__ == "__main__":
    action, ds, name = sys.argv[1:]
    runs = ("e0-e4-01", "fields-paired-02", "anchor-quality-01", "anchor-repair-01")
    if ds != "spair" or name not in runs or action not in ("tail", "all"):
        raise SystemExit(2)
    log = Path(os.environ["SC_HOME"]) / "logs" / ds / (name + ".log")
    if action == "all":
        for other in log.parent.glob("*.lock"):
            if other.stem != name:
                with other.open("a") as lock:
                    if not acquire(lock):
                        raise SystemExit(
                            f"{other.stem} still active. Finish it before switching."
                        )
    try:
        sys.exit(
            follow(
                ["bash", "tools/molab.sh", "worker", ds, name],
                log,
                tail_only=action == "tail",
            )
        )
    except KeyboardInterrupt:
        print("Viewer stopped. Paste again to reattach or resume.")
