"""Write immutable checkpoint snapshots without blocking the next training epoch."""

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import storage as store


def save_weights(name, state):
    dest = store.RUN / name
    tmp = dest.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(dest)


def save_history(history, best):
    store.write(
        store.RUN / "history.json",
        {
            "selection": "maximum validation pair PCK@0.05",
            "best_epoch": best["epoch"],
            "best_score": best["score"],
            "epochs": history,
        },
    )


class Backups:
    def __init__(self):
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
        for p in store.RUN.iterdir():
            # All JSON and checkpoint files are replaced atomically.
            if p.suffix in (".json", ".pt") and p.name != "DONE.json":
                os.link(p, Path(tmp.name) / p.name)
        if store.LOG.is_file():
            shutil.copyfile(store.LOG, Path(tmp.name) / "run.log")
        self.pending = self.pool.submit(self.send, tmp, epoch)


def resume(model, optimizer, teacher, git):
    path = store.RUN / "latest.pt"
    if not path.exists():
        return [], None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["git"] != git:
        raise ValueError("Checkpoint belongs to a different commit")
    model.restore_trainable(saved["current"])
    optimizer.load_state_dict(saved["optimizer"])
    teacher.restore(saved["teacher"])
    history = saved["history"]
    best = saved["best"]
    if [e["epoch"] for e in history] != list(range(1, len(history) + 1)):
        raise ValueError("Invalid training history")
    # latest.pt is self-contained even if interrupted between remote file updates.
    save_weights("best.pt", best)
    save_history(history, best)
    print("Restored epoch", len(history), "best", best["epoch"])
    return history, best
