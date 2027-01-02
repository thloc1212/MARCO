"""Validation-only evaluation of the fitted quality model on masked keypoints."""

from collections import defaultdict
from statistics import fmean

import torch

from . import storage as store
from .anchor_quality import evidence, labels
from .experiment import MINING_SIZE, Features, coords, pairs, records, side_len
from .mining import get_mask, mine, partition
from .run_audit import run_phase


@torch.inference_mode()
def probe(features, head, spec):
    row, _ = records("val", spec)
    known, withheld = partition(row)
    result = {"id": spec[0], "class": row["category"], "hidden": 0, "candidates": []}
    if not known:
        return result
    result["hidden"] = len(withheld)
    size = MINING_SIZE
    maps = torch.stack([features.get(row, s) for s in ("src", "trg")])
    masks = torch.stack([get_mask(row, s) for s in ("src", "trg")]).to(maps.device)
    links = torch.stack([coords(row, s, size) for s in ("src", "trg")]).to(maps.device)
    scales = [side_len(row, s, size) for s in ("src", "trg")]
    visible = links[:, known]
    status, bank = mine(maps, masks, visible, training=True, candidates=True)
    result["status"] = status
    if bank is None:
        return result
    pts, x, valid = evidence(
        maps, masks, visible, scales, bank, links[0, withheld].round()
    )
    prob = head(x).flatten().sigmoid()
    hit = labels(pts, links[1, withheld], scales[1])
    far = torch.cdist(links[0, withheld], visible[0]).amin(1) > 0.10 * scales[0]
    result["candidates"] = torch.stack([prob, hit, x[:, 4], far.float()], dim=1)[
        valid
    ].tolist()
    return result


def exchange_probe(rows):
    """Exact expectation under uniform within-pair exchanges on sparse probes.

    No simulation seed required. Labels are used only after both pools are fixed.
    """
    total = correct = swaps = directions = 0
    lost = recovered = 0.0
    for row in rows:
        groups = [([], []), ([], [])]
        for p, hit, keep, far in row["candidates"]:
            remove, replace = groups[int(far)]
            if keep:
                total += 1
                correct += int(hit)
                if p < 0.5:
                    remove.append(hit)
            elif p >= 0.5:
                replace.append(hit)
        changed = False
        for remove, replace in groups:
            k = min(len(remove), len(replace))
            if k:
                changed = True
                swaps += k
                lost += k * fmean(remove)
                recovered += k * fmean(replace)
        directions += int(changed)
    return {
        "selected": total,
        "changed_directions": directions,
        "exchanges": swaps,
        "expected_lost": round(lost, 4),
        "expected_recovered": round(recovered, 4),
        "original_precision_pct": round(100 * correct / max(1, total), 4),
        "expected_precision_pct": round(
            100 * (correct - lost + recovered) / max(1, total), 4
        ),
    }


def aggregate(rows):
    data = [
        (r["class"], p, int(hit), int(keep), int(far))
        for r in rows
        for p, hit, keep, far in r["candidates"]
    ]
    hidden = sum(r["hidden"] for r in rows)
    if not data or not hidden:
        raise ValueError("No validation probes")
    old = {i for i, r in enumerate(data) if r[3]}

    def stats(sel):
        sub = [data[i] for i in sorted(sel)]
        good = sum(r[2] for r in sub)
        far = [r for r in sub if r[4]]
        return {
            "count": len(sel),
            "correct": good,
            "precision_pct": round(100 * good / max(len(sel), 1), 4),
            "correct_per_hidden_pct": round(100 * good / hidden, 4),
            "far_count": len(far),
            "far_correct": sum(r[2] for r in far),
        }

    def rank(stratify):
        groups = defaultdict(list)
        for i, (cat, p, hit, keep, far) in enumerate(data):
            groups[cat, far if stratify else None].append(i)
        selected = set()
        for ids in groups.values():
            n = sum(data[i][3] for i in ids)
            selected.update(sorted(ids, key=lambda i: -data[i][1])[:n])
        return dict(
            **stats(selected),
            recovered=sum(data[i][2] for i in selected - old),
            lost=sum(data[i][2] for i in old - selected),
        )

    return {
        "hidden": hidden,
        "raw": stats(set(range(len(data)))),
        "original_filter": stats(old),
        "within_pair_exchange": exchange_probe(rows),
        "same_count_per_class": rank(False),
        "same_count_per_class_and_distance": rank(True),
        "brier": fmean((p - y) ** 2 for _, p, y, _, _ in data),
        "constant_brier": fmean(y for _, _, y, _, _ in data)
        * (1 - fmean(y for _, _, y, _, _ in data)),
    }


@torch.inference_mode()
def assess(model, folder, device, limit):
    # Called after testing. Replace the student with its selected EMA snapshot.
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.marco.load_state_dict(saved["ema"])
    model.eval()

    def factory():
        feats = Features("marco", model.marco, device, MINING_SIZE, limit)
        return lambda spec: probe(feats, model.quality, spec)

    rows = run_phase(
        folder / "shards" / "quality-val",
        pairs("val"),
        1024,
        factory,
        "quality-val",
        store.snapshot,
    )
    summary = aggregate(rows)
    if summary["hidden"] != 11508:
        raise ValueError("Unexpected validation split")
    store.write(folder / "quality-val.json", summary)
    return summary
