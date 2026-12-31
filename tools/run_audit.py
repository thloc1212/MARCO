"""Resume an immutable audit from independent, atomic JSONL gzip shards."""

from importlib.metadata import version
import gc
import gzip
import json
import random
import sys
import time
import torch
import numpy as np

from . import storage as store
from .experiment import Features, SIZE, MINING_SIZE, pairs, evaluate_pair, load_model
from .mining import probe
from .metrics import compare, mining_metrics, test_metrics


def run_phase(path, cases, size, factory, name, backup):
    path.mkdir(parents=True, exist_ok=True)
    batch = None
    begin = time.monotonic()
    all_rows = []
    n = 0
    for start in range(0, len(cases), size):
        group = cases[start : start + size]
        target = path / f"{start:05d}.jsonl.gz"
        if target.exists():
            with gzip.open(target, "rt") as f:
                rows = [json.loads(line) for line in f]
            print(f"{name} resume verified {target.name}, {len(rows)} pairs")
        else:
            if batch is None:
                batch = factory()
                print(f"{name} checking first real pair")
            rows = []
            for spec in group:
                row = batch(spec)
                if n == 0:
                    print(f"{name} smoke passed: {spec[0]}")
                rows.append(row)
                n += 1
                if n % 50 == 0 or n in (1, 10):
                    seconds = time.monotonic() - begin
                    done = start + len(rows)
                    print(
                        f"{name} {done}/{len(cases)} | {n / seconds:.2f} pairs/s | ETA {(len(cases) - done) * seconds / n / 60:.1f} min"
                    )
            tmp = target.with_suffix(".part")
            with gzip.open(tmp, "wt", compresslevel=3) as f:
                for row in rows:
                    f.write(
                        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                    )
            tmp.replace(target)
            backup()
            print(f"{name} Drive verified through {start + len(group)}/{len(cases)}")
        if [r["id"] for r in rows] != [s[0] for s in group]:
            raise ValueError("Invalid resume shard: " + str(target))
        all_rows.extend(rows)
    return all_rows


def model_step(kind, device):
    label = "diy" if kind == "diy" else "marco"
    res = MINING_SIZE if kind == "mining" else SIZE
    model = load_model(label, device)
    print(label, "parameters", sum(p.numel() for p in model.parameters()), "input", res)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    features = Features(label, model, device, res, limit=32 if mem >= 24 else 8)
    if kind == "mining":
        return lambda spec: probe(features, spec)
    return lambda spec: evaluate_pair(features, spec)


@torch.inference_mode()
def main():
    if store.RUN_ID != "e0-e4-01":
        raise RuntimeError("Wrong audit run ID")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    store.check_run()
    out = store.RUN
    if (out / "DONE.json").exists():
        return
    config = {
        "git": store.git_sha(),
        "run": store.RUN_ID,
        "datasets": ["SPair-71k", "SPair-U"],
        "test_size": SIZE,
        "mining_size": MINING_SIZE,
        "mining_flow_k": 7,
        "seed": 17,
        "assets": store.ASSETS,
        "E0": "MARCO SPair-only released checkpoint",
        "E1": "Same ordered image pairs, old and new labels scored separately",
        "E2": "Nearest old landmark distance in normalized source box units. near <= 0.10",
        "E3": "validation only, hide max(1,floor(n/3)), frozen MARCO as teacher proxy, GT object masks",
        "E4": "DIY-SC 0300 DINO-B/14 on the same pairs. Window 7, beta .02. No SD or reranking.",
        "metric": "PCK percent, pair mean, square resize. Also report DIY native aspect.",
        "references": {"MARCO_spair@.10": 87.2, "MARCO_spair_u@.10": 67.5},
    }
    meta = out / "config.json"
    if not meta.exists():
        store.write(meta, config)
    if json.loads(meta.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Config mismatch")
    store.write(
        out / "environment.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "python": sys.version,
            "cuda": torch.version.cuda,
            "versions": {
                pkg: version(pkg)
                for pkg in [
                    "numpy",
                    "torch",
                    "torchvision",
                    "timm",
                    "pillow",
                    "scipy",
                    "torch-kmeans",
                    "einops",
                    "omegaconf",
                ]
            },
        },
    )
    store.snapshot()
    specs = pairs("test")

    def evaluate(kind, name, split, chunk):
        gc.collect()
        torch.cuda.empty_cache()
        print("Starting", name)
        return run_phase(
            out / "shards" / kind,
            split,
            chunk,
            lambda: model_step(kind, "cuda"),
            name,
            store.snapshot,
        )

    marco = evaluate("marco", "E0-E2 MARCO", specs, 1024)
    report = test_metrics(marco)
    summary = {
        "E0": report["all_test"],
        "E1": report["matched"],
        "E2": {k: report["matched"][k] for k in ("near", "far", "within_pair")},
    }
    store.write(out / "marco.json", report)
    store.write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    store.snapshot()
    labels = evaluate("mining", "E3 masked validation", pairs("val"), 256)
    mining = mining_metrics(labels)
    store.write(out / "mining.json", mining)
    if not mining["all"]["before"]["count"] or not mining["all"]["after"]["count"]:
        raise RuntimeError(
            "No usable validation samples. Check the masks, flow and coordinate scaling."
        )
    summary["E3"] = {
        k: v for k, v in mining.items() if k not in ["category", "near", "far"]
    }
    store.write(out / "summary.json", summary)
    print("E3", json.dumps(summary["E3"], indent=2))
    store.snapshot()
    diy = evaluate("diy", "E4 DIY-SC DINO", specs, 1024)
    report = test_metrics(diy)
    store.write(out / "diy.json", report)
    summary["E4"] = {
        "all_test": report["all_test"],
        "matched": report["matched"],
        "aspect_preserved": report["aspect_preserved"],
        "comparison": compare(marco, diy),
    }
    store.write(out / "summary.json", summary)
    print("E4", json.dumps(summary["E4"], indent=2))
    print("All evaluation stages complete. Verifying final Drive copy...")
    store.snapshot(final=True)


if __name__ == "__main__":
    main()
