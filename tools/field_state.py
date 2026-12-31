"""Write immutable checkpoint snapshots without blocking the next training epoch."""

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import storage as store


def save_weights(folder, name, state):
    dest = folder / name
    tmp = dest.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(dest)


def save_history(folder, history, best):
    store.write(
        folder / "history.json",
        {
            "selection": "maximum validation pair PCK@0.05",
            "best_epoch": best["epoch"],
            "best_score": best["score"],
            "epochs": history,
        },
    )


class Backups:
    def __init__(self, folder):
        self.folder = folder
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        if self.pending:
            self.pending.result()

    @staticmethod
    def send(tmp, epoch):
        with tmp as name:
            store.upload(name, store.RR)
        print(f"Drive verified checkpoint through epoch {epoch}")

    def submit(self, epoch):
        if self.pending:
            self.pending.result()
        tmp = tempfile.TemporaryDirectory(dir=store.RUN.parent)
        arm = Path(tmp.name) / self.folder.name
        arm.mkdir()
        for p in self.folder.iterdir():
            # All JSON and checkpoint files are replaced atomically.
            if p.suffix in (".json", ".pt") and p.name != "DONE.json":
                os.link(p, arm / p.name)
        if store.LOG.is_file():
            shutil.copyfile(store.LOG, Path(tmp.name) / "run.log")
        self.pending = self.pool.submit(self.send, tmp, epoch)


def resume(folder, model, optimizer, teacher, git):
    path = folder / "latest.pt"
    if not path.exists():
        return [], None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["git"] != git or saved["arm"] != folder.name:
        raise ValueError("Checkpoint belongs to a different commit or experimental arm")
    model.restore_trainable(saved["current"])
    optimizer.load_state_dict(saved["optimizer"])
    teacher.restore(saved["teacher"])
    history = saved["history"]
    best = saved["best"]
    if [e["epoch"] for e in history] != list(range(1, len(history) + 1)):
        raise ValueError("Invalid training history")
    # latest.pt is self-contained even if interrupted between remote file updates.
    save_weights(folder, "best.pt", best)
    save_history(folder, history, best)
    print("Restored epoch", len(history), "best", best["epoch"])
    return history, best
