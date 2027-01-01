"""Audit only: fit on 17 E3 validation categories and predict the excluded category.
No weights, thresholds or labels from this audit enter Molab training.
Run from the MARCO checkout. Pass a directory of E3 mining shards as argument 1.
"""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def within_pair_rejection(rows):
    """Among correct raw probes only, compare far vs near in the same direction.
    Average eligible directions first so an unordered image pair has unit mass.
    """
    groups = defaultdict(list)
    for r in rows:
        bins = [[], []]
        for err, keep, d in zip(r["raw"], r["keep"], r["distance"], strict=True):
            if err is not None and err <= 0.05:
                bins[int(d > 0.1)].append(int(not keep))
        if all(bins):
            _, s, t = r["id"].split(":")[0].split("-")
            groups[(r["category"], *sorted([s, t]))].append([np.mean(b) for b in bins])
    if not groups:
        return None
    rates = 100 * np.stack([np.mean(v, axis=0) for v in groups.values()])
    gaps = rates[:, 1] - rates[:, 0]
    rng = np.random.default_rng(17)
    boot = np.concatenate(
        [rng.choice(gaps, size=(100, len(gaps))).mean(1) for _ in range(30)]
    )
    return {
        "eligible_directions": sum(map(len, groups.values())),
        "unordered_pairs": len(groups),
        "near_rejected_pct": round(float(rates[:, 0].mean()), 4),
        "far_rejected_pct": round(float(rates[:, 1].mean()), 4),
        "far_minus_near_pp": round(float(gaps.mean()), 4),
        "paired_ci95_pp": np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
    }


def audit(root):
    samples = []
    rows = []
    hidden = 0
    for path in sorted(root.glob("*.jsonl.gz")):
        with gzip.open(path) as stream:
            for line in stream:
                r = json.loads(line)
                rows.append(r)
                hidden += len(r["raw"])
                for err, keep, missing, d in zip(
                    r["raw"], r["keep"], r["missing_anchor"], r["distance"], strict=True
                ):
                    if err is None:
                        continue
                    fraction = r["kept_px"] / r["before_px"]
                    samples.append(
                        (
                            r["category"],
                            keep,
                            missing,
                            d,
                            fraction,
                            r["before_px"] / 630**2,
                            err,
                        )
                    )
    cats, keep, missed, d, retention, area, err = map(np.array, zip(*samples))
    # Only data available to the miner, with no hidden target, reverse-GT lookup or class ID.
    X = np.column_stack(
        [keep, missed, d, np.log1p(10 * d), retention, area, keep * retention, keep * d]
    )
    pred = np.zeros(len(cats))
    categories = sorted(set(cats))
    assert len(categories) == 18 and hidden == 11508
    for category in categories:
        test = cats == category
        tr = ~test
        norm = (X - X[tr].mean(0)) / (X[tr].std(0) + 1.0e-6)
        feats = np.column_stack([np.ones(len(tr)), norm])
        a = feats[tr]
        b = (err[tr] <= 0.05).astype(float)

        def loss(w, a=a, b=b):
            z = a @ w
            return (np.logaddexp(0, z) - z * b).sum() + 0.5 * w @ w, a.T @ (
                expit(z) - b
            ) + w

        res = minimize(loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B")
        if not res.success:
            raise RuntimeError(res.message)
        pred[test] = expit(feats[test] @ res.x)

    def stats(sel):
        return {
            "kept": int(sel.sum()),
            "correct": int((sel & (err <= 0.05)).sum()),
            "accuracy": round(100 * (err[sel] <= 0.05).mean(), 4),
            "far_count": int((sel & (d > 0.1)).sum()),
            "far_correct": int((sel & (d > 0.1) & (err <= 0.05)).sum()),
        }

    def probe(stratify):
        sel = np.zeros(len(keep), bool)
        better = equal = 0
        for cat in categories:
            group = cats == cat
            for strata in [d <= 0.1, d > 0.1] if stratify else [np.ones(len(d), bool)]:
                idx = np.where(group & strata)[0]
                n = keep[idx].sum()
                sel[idx[np.argsort(-pred[idx], kind="stable")[:n]]] = True
            delta = ((sel & group) & (err <= 0.05)).sum() - (
                (keep & group) & (err <= 0.05)
            ).sum()
            better += int(delta > 0)
            equal += int(delta == 0)
        return dict(
            **stats(sel),
            recovered=int((sel & ~keep & (err <= 0.05)).sum()),
            dropped=int((~sel & keep & (err <= 0.05)).sum()),
            classes_improved=better,
            classes_tied=equal,
        )

    return {
        "hidden": hidden,
        "within_pair_correct_proposals": within_pair_rejection(rows),
        "raw": stats(np.ones(len(d), bool)),
        "marco": stats(keep),
        "same_class_count": probe(False),
        "same_class_and_near_far_counts": probe(True),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
