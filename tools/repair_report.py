"""Compare with saved test predictions only, after the new model has been tested."""

import json
import tempfile
from pathlib import Path

from . import storage as store
from .quality_comparison import comparison, rows

# Hash the exact archived manifests rather than trusting a run name or a mutable branch.
ARCHIVES = (
    (
        "anchor-quality-01",
        "DONE.json",
        "0027e025865634da81a86f860f1a88e5c2bf07e11589c5e21a4d7e3043d29a4d",
        {"anchor_quality": "quality", "control": "reference"},
    ),
    (
        "fields-paired-02/joint",
        "complete.json",
        "6b02ee8aa39fad62ce4a1fdc88bb98f5609ad69cfef97a7a6aa770be6f3214f7",
        {"fields_joint": "."},
    ),
)


def load_archive(root, name, marker, expected, arms):
    origin = store.REMOTE + "/runs/spair/" + name
    manifest = root / marker
    store.rc("copyto", origin + "/" + marker, manifest, "--checksum")
    if store.digest(manifest) != expected:
        raise ValueError(f"Reference manifest changed for {name}")
    hashes = json.loads(manifest.read_bytes())["files"]
    # Request an explicit list. No checkpoint, optimizer, train data or log is needed.
    files = []
    for arm in arms.values():
        files.append((Path(arm) / "summary.json").as_posix())
        prefix = (Path(arm) / "shards/test").as_posix() + "/"
        parts = [f for f in hashes if f.startswith(prefix) and f.endswith(".jsonl.gz")]
        if len(parts) != 12:
            raise ValueError(f"Incomplete reference for {name}/{arm}")
        files.extend(parts)
    request = root / "files.txt"
    request.write_text("\n".join(files) + "\n")
    store.rc("copy", origin, root, "--checksum", "--files-from-raw", request)
    for f in files:
        if store.digest(root / f) != hashes[f]:
            raise ValueError(f"Reference checksum mismatch for {name}/{f}")


def compare_saved(folder, scores, difference):
    current = rows(folder)
    if len(current) != 12234:
        raise ValueError("Incomplete SPair test output")
    report = {}
    for archive in ARCHIVES:
        name, marker, checksum, arms = archive
        print("Reading archived predictions only", name)
        with tempfile.TemporaryDirectory(dir=store.RUN.parent) as tmp:
            root = Path(tmp)
            load_archive(root, *archive)
            for label, arm in arms.items():
                ref = root / arm
                saved = json.loads((ref / "summary.json").read_bytes())
                report[label] = {
                    "source": (Path(name) / arm).as_posix(),
                    "manifest": marker,
                    "manifest_sha256": checksum,
                    "best_epoch": saved["best_epoch"],
                    "scores": saved["scores"],
                    "delta_pp": difference(scores, saved["scores"]),
                    "paired": comparison(current, rows(ref)),
                }
    return report
