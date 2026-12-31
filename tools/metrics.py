"""Use image-pair PCK for SPair. E3 reports conditional precision and unconditional coverage separately."""

from collections import Counter
from statistics import fmean

THRESHOLDS = (0.01, 0.05, 0.10)


def mean(values):
    seq = list(values)
    return round(fmean(seq) * 100, 5) if seq else None


def pck(sequences):
    groups = [g for g in sequences if g]
    return {
        "pairs": len(groups),
        "points": sum(map(len, groups)),
        **{
            f"PCK@{a:.2f}": mean(sum(e <= a for e in g) / len(g) for g in groups)
            for a in THRESHOLDS
        },
    }


def delta(one, two):
    return {
        k: round(v - two[k], 5)
        for k, v in one.items()
        if k.startswith("PCK") and v is not None and two[k] is not None
    }


def split_distance(rows):
    out = {}
    for label, lo, hi in [("near", -1, 0.1), ("far", 0.1, float("inf"))]:
        out[label] = pck(
            [e for e, d in zip(r["new"], r["distance"]) if lo < d <= hi] for r in rows
        )
    # Avoid changing the pair population between the two means. A pair must
    # have both types of novel landmark to contribute to this contrast.
    mixed = [
        r
        for r in rows
        if r["distance"] and min(r["distance"]) <= 0.1 < max(r["distance"])
    ]
    near, far = [
        pck(
            [
                e
                for e, d in zip(r["new"], r["distance"], strict=True)
                if (d <= 0.1) == is_near
            ]
            for r in mixed
        )
        for is_near in (True, False)
    ]
    out["within_pair"] = {
        "pairs": len(mixed),
        "near": near,
        "far": far,
        "far_minus_near_pp": delta(far, near),
    }
    return out


def test_metrics(rows):
    shared = [r for r in rows if "new" in r]

    def scores(sub):
        old = pck(r["old"] for r in sub)
        new = pck(r["new"] for r in sub)
        return {
            "old": old,
            "new": new,
            "new_minus_old_pp": delta(new, old),
            **split_distance(sub),
        }

    groups = {}
    for field in ["category", "view", "occlusion", "scale_change", "truncation"]:
        groups[field] = {
            str(k): scores([r for r in shared if r[field] == k])
            for k in sorted({r[field] for r in shared})
        }
    common = scores(shared)
    report = {
        "all_test": pck(r["old"] for r in rows),
        "matched": common,
        "groups": groups,
    }
    if "old_native" in rows[0]:
        report["aspect_preserved"] = {
            "all_test": pck(r["old_native"] for r in rows),
            "matched_old": pck(r["old_native"] for r in shared),
            "matched_new": pck(r["new_native"] for r in shared),
        }
    return report


def compare(a, b):
    if [i["id"] for i in a] != [i["id"] for i in b]:
        raise ValueError("Model pair mismatch")
    changes = {}
    for label in ["all_old", "shared_old", "new", "near", "far"]:
        items = []
        for x, y in zip(a, b):
            if label != "all_old" and "new" not in x:
                continue
            k = "old" if label.endswith("old") else "new"
            group = []
            for j, (u, v) in enumerate(zip(x[k], y[k], strict=True)):
                if label in ("near", "far") and (
                    (x["distance"][j] <= 0.1) != (label == "near")
                ):
                    continue
                group.append((u, v))
            if group:
                items.append(group)
        marco = pck([e[0] for e in s] for s in items)
        diy = pck([e[1] for e in s] for s in items)
        changes[label] = {"pairs": len(items), "DIY_minus_MARCO_pp": delta(diy, marco)}
        for threshold in THRESHOLDS:
            changes[label][f"counts@{threshold:.2f}"] = dict(
                Counter(
                    "both"
                    if u <= threshold and v <= threshold
                    else "marco_only"
                    if u <= threshold
                    else "diy_only"
                    if v <= threshold
                    else "neither"
                    for s in items
                    for u, v in s
                )
            )
    return changes


def mining_metrics(rows):
    samples = [
        (e, keep, r["kept_px"] >= 100, d)
        for r in rows
        for e, keep, d in zip(r["raw"], r["keep"], r["distance"], strict=True)
    ]

    def describe(items):
        result = {"hidden": len(items)}
        for key, fn in [
            ("before", lambda e, k, g: e is not None),
            ("after", lambda e, k, g: k),
            ("rejected", lambda e, k, g: e is not None and not k),
            ("after_pair_minimum", lambda e, k, g: k and g),
        ]:
            available = [e for e, k, g, _ in items if fn(e, k, g)]
            if any(e is None for e in available):
                raise ValueError("Kept missing prediction")
            s = {
                "count": len(available),
                "coverage_pct": round(100 * len(available) / len(items), 5)
                if items
                else None,
            }
            for a in THRESHOLDS:
                n = sum(e <= a for e in available)
                s[f"@{a:.2f}"] = {
                    "correct": n,
                    "conditional_pct": round(100 * n / len(available), 5)
                    if available
                    else None,
                    "correct_per_hidden_pct": round(100 * n / len(items), 5)
                    if items
                    else None,
                }
            result[key] = s
        return result

    missing = [flag for r in rows for flag in r["missing_anchor"]]
    rejected = {"no_source_anchor": [], "target_inconsistent": []}
    for sample, flag in zip(samples, missing, strict=True):
        if sample[0] is not None and not sample[1]:
            rejected["no_source_anchor" if flag else "target_inconsistent"].append(
                sample
            )
    return {
        "rejected_by_reason": {k: describe(v)["before"] for k, v in rejected.items()},
        "pair_status": dict(Counter(r["status"] for r in rows)),
        "eligible_for_sampling_pairs": sum(r["kept_px"] >= 100 for r in rows),
        "pixels_before": sum(r["before_px"] for r in rows),
        "pixels_after": sum(r["kept_px"] for r in rows),
        "all": describe(samples),
        "near": describe([x for x in samples if x[3] <= 0.10]),
        "far": describe([x for x in samples if x[3] > 0.10]),
        "category": {
            cat: describe(
                [
                    (e, k, r["kept_px"] >= 100, d)
                    for r in rows
                    if r["category"] == cat
                    for e, k, d in zip(r["raw"], r["keep"], r["distance"], strict=True)
                ]
            )
            for cat in sorted({r["category"] for r in rows})
        },
    }
