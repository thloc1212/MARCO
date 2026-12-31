"""Linux test, temporary home only. Does not run the real worker."""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from launch import follow

if __name__ == "__main__" and len(sys.argv) > 1:
    home = Path.cwd()
    log = home / "mock.log"
    cmd = [
        "bash",
        "-c",
        "echo start; for i in {1..600}; do [[ -e release ]] && break; sleep 0.05; done; echo finish"
        if sys.argv[1] != "failure"
        else "echo error >&2; exit 19",
    ]
    try:
        sys.exit(follow(cmd, log, tail_only=sys.argv[1] == "tail"))
    except KeyboardInterrupt:
        sys.exit(130)


def test_launch():
    with tempfile.TemporaryDirectory() as home:
        path = Path(home) / "mock.log"

        def run(mode):
            return subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), mode],
                cwd=home,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )

        assert run("tail").wait(timeout=5) != 0 and not path.exists()
        proc = run("all")
        for _ in range(400):
            if path.exists() and "start" in path.read_text():
                break
            if proc.poll() is not None:
                raise AssertionError(proc.communicate()[0])
            time.sleep(0.03)
        assert "start" in path.read_text()
        os.killpg(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=6) == 130
        second = run("all")
        # Release the simulated worker only after the second viewer has attached.
        text = second.stdout.readline() + second.stdout.readline()
        (Path(home) / "release").touch()
        text += second.stdout.read()
        second.wait(timeout=10)
        assert (
            "already running" in text
            and "finish" in text
            and path.read_text().count("start") == 1
        )
        failed = run("failure")
        assert "error" in failed.communicate(timeout=6)[0] and failed.returncode == 19
        print(
            "Detached worker, Ctrl+C, tail-only, reattach, singleton and error handling passed"
        )


if __name__ == "__main__":
    test_launch()
