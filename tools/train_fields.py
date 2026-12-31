"""Joint training from a fresh MARCO task model and validation-selected evaluation."""

import gc
import json
import math
import random
import sys
import time

import torch

from models.fields import JointFields
from util.ema import get_ema_momentum

from . import storage as store
from .experiment import (
    SIZE,
    Features,
    coords,
    evaluate_pair,
    fresh_marco,
    pairs,
    predict,
    records,
    side_len,
)
from .field_data import precache, read_train, tiles
from .field_loss import LOG_KEYS, train_batch
from .field_state import Backups, resume, save_history, save_weights
from .field_teacher import OnlineTeacher, train_masks
from .metrics import delta, pck, test_metrics
from .run_audit import run_phase

# Fixed before training. These are historical results, never used in selection.
E0 = {
    "spair": [26.93898, 77.11735, 86.98235],
    "shared_old": [27.46288, 78.92134, 88.68605],
    "unseen": [4.90838, 41.58826, 67.64903],
    "unseen_no_tv": [5.21803, 43.30844, 68.74620],
    "unseen_tv": [0.95833, 19.64444, 53.65278],
}
EPOCHS = 8
TRAIN_SIZE = 630
SEED = 17
BRANCH = {"fields": 8, "grid": 28, "iterations": 32}
FIELD_LR = 3e-4
VISUAL_LR = 1e-4


def make_optimizer(model):
    base = [p for p in model.marco.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": base, "lr": VISUAL_LR},
            {"params": model.fields.parameters(), "lr": FIELD_LR},
            {"params": [model.strength], "lr": 1e-3, "weight_decay": 0.0},
        ],
        weight_decay=0.0,
    )


def schedule(opt, progress):
    t = max(0.0, min(1.0, (progress - 0.05) / 0.95))
    factor = min(1.0, progress / 0.05) * (0.1 + 0.9 * (1 + math.cos(math.pi * t)) / 2)
    for group, lr in zip(opt.param_groups, [VISUAL_LR, FIELD_LR, 1e-3], strict=True):
        group["lr"] = lr * factor
    return 1.0 + 2.5 * (1 + math.cos(math.pi * t)) / 2


def train_epoch(model, opt, teacher, data, epoch, width, amp):
    keys, links, rgb, cache, masks = data
    batches = tiles(keys, links, width, SEED + epoch)
    torch.manual_seed(SEED + epoch)
    rng = random.Random(37 * SEED + epoch)
    model.train()
    started = time.monotonic()
    totals = None
    seen = 0
    print(
        f"Train epoch {epoch}/{EPOCHS}: {len(links)} directed pairs, {len(batches)} optimizer steps"
    )
    for step, batch in enumerate(batches, 1):
        sigma = schedule(opt, ((epoch - 1) + step / len(batches)) / EPOCHS)
        opt.zero_grad(set_to_none=True)
        # One uniform ordered pair per tile for the expensive Delaunay flow.
        # All real links in the tile still contribute to both supervised terms.
        pair = rng.choice(batch)
        points = teacher.targets(pair, cache, masks, amp)
        loss, values = train_batch(
            model, batch, rgb, cache, amp, sigma, mined=(pair, points)
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 0.1, error_if_nonfinite=True
        )
        if step == 1 and (not torch.isfinite(values).all() or norm.item() == 0):
            raise FloatingPointError("First joint batch has invalid loss or gradients")
        opt.step()
        teacher.step(
            get_ema_momentum((epoch - 1) * len(batches) + step - 1, 5 * len(batches))
        )
        totals = values if totals is None else totals + values
        seen += len(batch)
        if step == 1 or step % 50 == 0 or step == len(batches):
            report = dict(zip(LOG_KEYS, (totals / step).tolist(), strict=True))
            if not all(map(math.isfinite, report.values())):
                raise FloatingPointError("Non-finite losses")
            eta = (time.monotonic() - started) * (len(batches) - step) / step / 60
            if step == 1:
                print("First real training step passed (counted once).")
            print(
                f"epoch {epoch}/{EPOCHS} step {step}/{len(batches)} pairs {seen} "
                + " ".join(f"{k}={v:.5f}" for k, v in report.items())
                + f" ETA {eta:.1f} min"
            )
    if seen != len(links):
        raise ValueError("Training pairs missing")
    if report["dense_points"] == 0:
        raise ValueError(
            "No valid dense matches in the entire epoch. Check training masks."
        )
    return dict(
        report,
        steps=len(batches),
        pairs=seen,
        seconds=round(time.monotonic() - started, 2),
    )


@torch.inference_mode()
def validate(model, device, limit):
    model.eval()
    feats = Features("fields", model, device, SIZE, limit)
    results = [[], []]
    cases = pairs("val")
    print(f"Validation: {len(cases)} SPair val pairs, {SIZE}px")
    for i, spec in enumerate(cases, 1):
        r, _ = records("val", spec)
        pred = predict(feats, r, coords(r, "src", SIZE))
        target = coords(r, "trg", SIZE)
        scale = side_len(r, "trg", SIZE)
        for seq, xy in zip(results, pred, strict=True):
            seq.append(((xy - target).norm(dim=1) / scale).tolist())
        if i % 1000 == 0:
            print("val", i, "/", len(cases))
    return {"joint": pck(results[0]), "visual_only": pck(results[1])}


def fit(model, device, cfg, limit):
    opt = make_optimizer(model)
    teacher = OnlineTeacher(model)
    history, best = resume(model, opt, teacher, cfg["git"])
    if len(history) < EPOCHS:
        print("Loading train annotations and caching frozen DINO blocks")
        keys, links = read_train()
        masks = train_masks(keys, TRAIN_SIZE, device)
        rgb, cache = precache(model, keys, TRAIN_SIZE, device, cfg["bf16"], cfg["tile"])
        with Backups() as uploader:
            for epoch in range(len(history) + 1, EPOCHS + 1):
                stats = train_epoch(
                    model,
                    opt,
                    teacher,
                    (keys, links, rgb, cache, masks),
                    epoch,
                    cfg["tile"],
                    cfg["bf16"],
                )
                val = validate(model, device, limit)
                history.append(dict(epoch=epoch, train=stats, validation=val))
                current = model.trainable_state()
                score = val["joint"]["PCK@0.05"]
                if best is None or score > best["score"]:
                    best = dict(
                        epoch=epoch,
                        score=score,
                        weights=current,
                        git=cfg["git"],
                        branch=BRANCH,
                    )
                    save_weights("best.pt", best)
                save_weights(
                    "latest.pt",
                    dict(
                        current=current,
                        teacher=teacher.state(),
                        best=best,
                        optimizer=opt.state_dict(),
                        history=history,
                        git=cfg["git"],
                    ),
                )
                save_history(history, best)
                print(
                    f"Epoch {epoch}: val {val}, best epoch {best['epoch']} @.05 {best['score']:.4f}"
                )
                uploader.submit(epoch)
    model.restore_trainable(best["weights"])
    model.eval()
    return best["epoch"], best["score"]


def report(rows, visual):
    part = []
    for r in rows:
        row = {
            k: r[k]
            for k in (
                "id",
                "category",
                "view",
                "occlusion",
                "scale_change",
                "truncation",
            )
        }
        for key in ["old", "new"]:
            if key in r:
                row[key] = r[key + "_visual" if visual else key]
        if "new" in r:
            row["distance"] = r["distance"]
        part.append(row)
    full = test_metrics(part)
    summary = {
        "spair": full["all_test"],
        "shared_old": full["matched"]["old"],
        "unseen": full["matched"]["new"],
        "unseen_no_tv": pck(
            r["new"] for r in part if "new" in r and r["category"] != "tvmonitor"
        ),
        "unseen_tv": pck(
            r["new"] for r in part if "new" in r and r["category"] == "tvmonitor"
        ),
    }
    return full, summary


@torch.inference_mode()
def evaluate(model, device, limit, best_epoch, score):
    print("Test best epoch", best_epoch, "SPair-71k and SPair-U at", SIZE)

    def factory():
        feats = Features("fields", model, device, SIZE, limit)
        return lambda spec: evaluate_pair(feats, spec)

    rows = run_phase(
        store.RUN / "shards" / "test",
        pairs("test"),
        1024,
        factory,
        "Joint + visual-only",
        store.snapshot,
    )
    joint_detail, joint = report(rows, False)
    visual_detail, visual = report(rows, True)
    baseline = {
        name: dict(zip(["PCK@0.01", "PCK@0.05", "PCK@0.10"], vals, strict=True))
        for name, vals in E0.items()
    }
    summary = {
        "best_epoch": best_epoch,
        "best_validation_PCK@0.05": score,
        "joint": joint,
        "visual_only_same_weights": visual,
        "e0_e4_01": baseline,
        "joint_minus_E0_pp": {k: delta(joint[k], baseline[k]) for k in joint},
        "joint_minus_visual_pp": {k: delta(joint[k], visual[k]) for k in joint},
    }
    store.write(store.RUN / "joint.json", joint_detail)
    store.write(store.RUN / "visual_only.json", visual_detail)
    store.write(store.RUN / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    store.snapshot(final=True)


def main():
    if store.RUN_ID != "fields-joint-01":
        raise RuntimeError("Specify the fields-joint-01 run through tools/molab.sh")
    store.check_run()
    if (store.RUN / "DONE.json").exists():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mem = torch.cuda.get_device_properties(device).total_memory / 2**30
    amp = torch.cuda.is_bf16_supported()
    cfg = {
        "git": store.git_sha(),
        "run": store.RUN_ID,
        "seed": SEED,
        "assets": store.ASSETS,
        "initialization": "Pretrained DINOv2 only. Fresh adapters, upsampler and fields.",
        "teacher": "Online EMA of student visual parameters. One pair per tile, up to 300 targets.",
        "branch": BRANCH,
        "epochs": EPOCHS,
        "train_size": TRAIN_SIZE,
        "eval_size": SIZE,
        "tile": 4 if mem >= 48 else 3,
        "bf16": amp,
        "visual_lr": VISUAL_LR,
        "field_lr": FIELD_LR,
        "selection": "val PCK@0.05",
        "train": "SPair-71k/trn",
        "validation": "SPair-71k/val",
        "test": ["SPair-71k/test", "SPair-U"],
    }
    meta = store.RUN / "config.json"
    if meta.exists():
        saved = json.loads(meta.read_text())
        if saved["bf16"] != amp or (saved["tile"] > 3 and mem < 48):
            raise RuntimeError("Resume with a compatible GPU")
        cfg["tile"] = saved["tile"]
        if json.loads(json.dumps(cfg)) != saved:
            raise ValueError("A different configuration owns this run")
    else:
        store.write(meta, cfg)
    store.write(
        store.RUN / "environment.json",
        dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=sys.version,
            gpu=torch.cuda.get_device_name(device),
            memory_gib=round(mem, 1),
        ),
    )
    store.snapshot()
    print(
        "Single-stage joint training from fresh task weights (DINOv2 only)",
        cfg["run"],
        "epochs",
        EPOCHS,
        "BF16",
        amp,
        "tile",
        cfg["tile"],
    )
    model = JointFields(fresh_marco(device), **BRANCH).to(device)
    print(
        "Trainable",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        "new",
        1 + sum(p.numel() for p in model.fields.parameters()),
    )
    limit = 36 if mem >= 48 else 10
    best_epoch, score = fit(model, device, cfg, limit)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(model, device, limit, best_epoch, score)


if __name__ == "__main__":
    main()
