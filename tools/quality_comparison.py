"""Paired PCK deltas from saved test shards only. No refitting or inference."""

import gzip
import json
from collections import defaultdict

import numpy as np


def rows(path):
    result = {}
    for part in sorted((path / "shards" / "test").glob("*.jsonl.gz")):
        with gzip.open(part) as f:
            for line in f:
                r = json.loads(line)
                if r["id"] in result:
                    raise ValueError("Duplicate image-pair ID")
                result[r["id"]] = r
    return result


def comparison(current, ref):
    """The two directions of one image pair form a single bootstrap unit."""
    if not current or current.keys() != ref.keys():
        raise ValueError("Different test pair sets")
    groups = defaultdict(lambda: defaultdict(list))
    for name in sorted(current):
        r = current[name]
        b = ref[name]
        _, src, tgt = name.split(":")[0].split("-")
        cat = r["category"]
        unit = (cat, *sorted((src, tgt)))
        if cat != b["category"] or ("new" in r) != ("new" in b):
            raise ValueError("Mismatched pair metadata")
        for key in ("old", "new"):
            if key not in r:
                continue
            for th in (0.01, 0.05, 0.10):
                delta = (
                    100
                    * sum(
                        int(x <= th) - int(y <= th)
                        for x, y in zip(r[key], b[key], strict=True)
                    )
                    / len(r[key])
                )
                groups[key, th][unit].append(delta)
    summary = {}
    for (key, th), units in groups.items():
        if any(len(v) != 2 for v in units.values()):
            raise ValueError("Missing reverse direction")
        rng = np.random.default_rng(17)
        means = np.array([np.mean(v) for v in units.values()])
        samples = np.concatenate(
            [rng.choice(means, size=(100, len(means))).mean(1) for _ in range(30)]
        )
        summary[f"{key}@{th:.2f}"] = {
            "unordered_pairs": len(means),
            "delta_pp": round(float(means.mean()), 5),
            "paired_ci95_pp": np.percentile(samples, [2.5, 97.5]).round(5).tolist(),
        }
    return summary
