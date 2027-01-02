"""Joint training from a fresh MARCO task model and validation-selected evaluation."""

import gc
import hashlib
import json
import math
import sys
import time

import torch

from models.fields import JointFields
from util.ema import get_ema_momentum
from util.losses import WarmupCosineSchedule

from . import storage as store
from .anchor_quality import LR as QUALITY_LR
from .anchor_quality import QualityTeacher
from .anchor_repair import RUN_ID as REPAIR_ID
from .anchor_repair import RepairTeacher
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
from .field_data import plan, precache, read_train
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
BRANCH = {"fields": 8, "grid": 28, "iterations": None}
RUN_ID = "fields-paired-02"
BATCH = 12
FIELD_LR = 3e-4
VISUAL_LR = 1e-4


def make_optimizer(model):
    groups = [
        {
            "name": "visual",
            "params": [p for p in model.marco.parameters() if p.requires_grad],
            "lr": VISUAL_LR,
        }
    ]
    if model.fields is not None:
        groups.extend(
            [
                {
                    "name": "fields",
                    "params": list(model.fields.parameters()),
                    "lr": FIELD_LR,
                },
                {"name": "strength", "params": [model.strength], "lr": 1e-3},
            ]
        )
    if hasattr(model, "quality"):
        groups.append(
            {
                "name": "quality",
                "params": list(model.quality.parameters()),
                "lr": QUALITY_LR,
            }
        )
    actual = [id(p) for group in groups for p in group["params"]]
    intended = {
        id(p)
        for k, p in model.named_parameters()
        if ".adapter." in k
        or k.startswith(("marco.upscale.", "fields.", "quality."))
        or k == "strength"
    }
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if set(actual) != intended or intended != trainable or len(actual) != len(intended):
        raise ValueError("Frozen, missing or repeated task parameters")
    return torch.optim.AdamW(groups, weight_decay=0.0)


def fingerprint(model):
    result = hashlib.sha256()
    for name, value in model.marco.named_parameters():
        if value.requires_grad:
            result.update(name.encode())
            result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def verify_changes(model, before, steps, *, require_all=True):
    after = model.trainable_state()
    changes = {name: float((after[name] - p).norm()) for name, p in before.items()}
    same = [k for k, v in changes.items() if not v]
    if not all(map(math.isfinite, changes.values())) or (
        steps >= 5 and require_all and same
    ):
        raise RuntimeError(
            f"Nonfinite or unchanged task parameters after {steps} steps: {same}"
        )
    print(
        f"Optimizer audit after {steps} steps: {len(changes) - len(same)}/{len(changes)} tensors changed"
    )
    return changes


def train_epoch(model, opt, teacher, data, epoch, amp, *, planned=None):
    links, rgb, cache, masks = data
    quality = isinstance(teacher, QualityTeacher)
    if quality:
        teacher.begin()
        bce_total = cache.new_zeros((), dtype=torch.float32)
        bce_steps = 0
    batches = plan(links, epoch, EPOCHS, SEED, BATCH)
    torch.manual_seed(SEED + epoch)
    # Match configs/train/train.yaml. These are step counts, independent of epoch count.
    offset = (epoch - 1) * len(batches)
    smoothing = WarmupCosineSchedule(1000, 3.5, 3.5, 12000, 1.0, offset)
    model.train()
    started = time.monotonic()
    totals = None
    seen = attempted = kept = 0
    initial = model.trainable_state()
    grad_totals = {
        g["name"]: torch.zeros((), device=cache.device) for g in opt.param_groups
    }
    print(
        f"Train epoch {epoch}/{planned or EPOCHS}: {len(links)} directed pairs, {len(batches)} optimizer steps"
    )
    sampler = torch.Generator(device=cache.device)
    for step, (batch, candidates) in enumerate(batches, 1):
        sigma = smoothing.step()
        opt.zero_grad(set_to_none=True)
        mined = []
        for j, pair in enumerate(batch[:candidates]):
            attempted += 1
            # Field augmentations and earlier mining successes cannot change this sample's RNG.
            sampler.manual_seed(SEED + (offset + step) * BATCH + j)
            if quality:
                result = teacher.targets(
                    pair, cache, masks, amp, sampler, model.quality, offset + step
                )
                if result is not None:
                    mined.append((pair, *result))
            else:
                points = teacher.targets(pair, cache, masks, amp, sampler)
                if points is not None:
                    mined.append((pair, points))
        kept += len(mined)
        loss, values = train_batch(model, batch, rgb, cache, amp, sigma, mined=mined)
        if quality:
            qloss = teacher.quality_loss(model.quality, offset + step)
            if qloss is not None:
                loss = loss + qloss
                bce_total += qloss.detach()
                bce_steps += 1
        loss.backward()
        if step == 1:
            missing = [
                k
                for k, p in model.named_parameters()
                if p.requires_grad != (p.grad is not None)
                and not (quality and not bce_steps and k.startswith("quality."))
            ]
            if missing or not torch.isfinite(values).all():
                raise FloatingPointError(
                    f"Invalid first batch or disconnected parameters: {missing}"
                )
        for group in opt.param_groups:
            if group["name"] == "quality" and not bce_steps:
                continue
            # A large auxiliary gradient should never consume MARCO's clipping budget.
            norm = torch.nn.utils.clip_grad_norm_(
                group["params"], 0.1, error_if_nonfinite=True
            )
            grad_totals[group["name"]] += norm.detach()
        opt.step()
        teacher.step(get_ema_momentum(offset + step - 1, 5 * len(batches)))
        if step == min(5, len(batches)):
            changes = verify_changes(
                model,
                initial,
                step,
                require_all=epoch == 1 and (not quality or bce_steps > 0),
            )
            del initial
        totals = values if totals is None else totals + values
        seen += len(batch)
        if step == 1 or step % 50 == 0 or step == len(batches):
            report = dict(zip(LOG_KEYS, (totals / step).tolist(), strict=True))
            if model.fields is None:
                report = {
                    k: report[k]
                    for k in ("loss", "visual_ce", "dense_l2", "dense_points")
                }
            if quality:
                report["quality_bce"] = float(bce_total) / max(1, bce_steps)
                report["loss"] += report["quality_bce"]
            if isinstance(teacher, RepairTeacher):
                counts = teacher.metrics()
                report["exchange_pct"] = counts["exchange_pct"]
                report["changed_pairs"] = counts["changed_pairs"]
            if not all(map(math.isfinite, report.values())):
                raise FloatingPointError("Non-finite losses")
            eta = (time.monotonic() - started) * (len(batches) - step) / step / 60
            if step == 1:
                print("First real training step passed (counted once).")
                if cache.is_cuda:
                    print(
                        f"GPU peak allocated {torch.cuda.max_memory_allocated(cache.device) / 2**30:.2f} GiB"
                    )
            print(
                f"epoch {epoch}/{planned or EPOCHS} step {step}/{len(batches)} pairs {seen} "
                + " ".join(f"{k}={v:.5f}" for k, v in report.items())
                + f" sigma={sigma:.3f} dense_pairs={kept}/{attempted} ETA {eta:.1f} min"
            )
    if seen != len(links) or attempted != len(range(epoch - 1, len(links), EPOCHS)):
        raise ValueError("Training pairs missing")
    if attempted and not kept:
        raise ValueError(
            "No valid dense matches in the entire epoch. Check training masks."
        )
    if quality:
        if not bce_steps or not grad_totals["quality"].item():
            raise RuntimeError("No online supervision for the quality head")
        report["probe"] = teacher.metrics()
        print("Training reliability probes", report["probe"])
    return dict(
        report,
        steps=len(batches),
        pairs=seen,
        dense_attempts=attempted,
        dense_kept=kept,
        sigma_end=sigma,
        update_l2=changes,
        mean_grad_before_clip={k: float(v / step) for k, v in grad_totals.items()},
        seconds=round(time.monotonic() - started, 2),
    )


def features(model, device, limit):
    if model.fields is None:
        return Features("marco", model.marco, device, SIZE, limit)
    return Features("fields", model, device, SIZE, limit)


@torch.inference_mode()
def validate(model, device, limit):
    model.eval()
    feats = features(model, device, limit)
    visual_name = "quality" if hasattr(model, "quality") else "control"
    results = (
        {visual_name: []} if model.fields is None else {"joint": [], "visual_only": []}
    )
    cases = pairs("val")
    print(f"Validation: {len(cases)} SPair val pairs, {SIZE}px")
    for i, spec in enumerate(cases, 1):
        r, _ = records("val", spec)
        pred = predict(feats, r, coords(r, "src", SIZE))
        target = coords(r, "trg", SIZE)
        scale = side_len(r, "trg", SIZE)
        if model.fields is None:
            pred = (pred,)
        for seq, xy in zip(results.values(), pred, strict=True):
            seq.append(((xy - target).norm(dim=1) / scale).tolist())
        if i % 1000 == 0:
            print("val", i, "/", len(cases))
    return {k: pck(seq) for k, seq in results.items()}


def fit(model, device, cfg, limit, folder):
    arm = folder.name
    opt = make_optimizer(model)
    quality = hasattr(model, "quality")
    if cfg.get("run") == REPAIR_ID:
        teacher = RepairTeacher(model)
    else:
        teacher = QualityTeacher(model) if quality else OnlineTeacher(model)
    epochs = cfg.get("fit_epochs", EPOCHS)
    history, best = resume(folder, model, opt, teacher, cfg["git"])
    if len(history) < epochs:
        print("Loading train annotations and caching frozen DINO blocks")
        keys, links = read_train(scales=teacher.scales) if quality else read_train()
        masks = train_masks(keys, TRAIN_SIZE, device)
        rgb, cache = precache(model, keys, TRAIN_SIZE, device, cfg["bf16"], 4)
        with Backups(folder) as uploader:
            for epoch in range(len(history) + 1, epochs + 1):
                stats = train_epoch(
                    model,
                    opt,
                    teacher,
                    (links, rgb, cache, masks),
                    epoch,
                    cfg["bf16"],
                    planned=epochs,
                )
                val = validate(model, device, limit)
                history.append({"epoch": epoch, "train": stats, "validation": val})
                current = model.trainable_state()
                score = val[arm]["PCK@0.05"]
                if best is None or score > best["score"]:
                    best = {
                        "epoch": epoch,
                        "score": score,
                        "weights": current,
                        "git": cfg["git"],
                        "arm": arm,
                        "branch": dict(BRANCH, use_fields=model.fields is not None),
                    }
                    if quality:
                        best["ema"] = teacher.state()["ema"]
                    save_weights(folder, "best.pt", best)
                save_weights(
                    folder,
                    "latest.pt",
                    {
                        "current": current,
                        "teacher": teacher.state(),
                        "best": best,
                        "optimizer": opt.state_dict(),
                        "history": history,
                        "git": cfg["git"],
                        "arm": arm,
                    },
                )
                save_history(folder, history, best)
                print(
                    f"{arm} epoch {epoch}: val {val}, best epoch {best['epoch']} @.05 {best['score']:.4f}"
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
def evaluate(model, device, limit, best_epoch, score, folder):
    arm = folder.name
    print("Test", arm, "best epoch", best_epoch, "SPair-71k and SPair-U at", SIZE)

    def factory():
        feats = features(model, device, limit)
        return lambda spec: evaluate_pair(feats, spec)

    rows = run_phase(
        folder / "shards" / "test", pairs("test"), 1024, factory, arm, store.snapshot
    )
    detail, result = report(rows, False)
    summary = {
        "best_epoch": best_epoch,
        "best_validation_PCK@0.05": score,
        "scores": result,
    }
    store.write(folder / "metrics.json", detail)
    if model.fields is not None:
        detail, off = report(rows, True)
        store.write(folder / "visual_only.json", detail)
        summary["visual_only_same_weights"] = off
        summary["joint_minus_visual_pp"] = difference(result, off)
    print(arm, json.dumps(summary, indent=2))
    return summary


def difference(a, b):
    return {k: delta(a[k], b[k]) for k in a}


def run_arm(arm, device, cfg, limit):
    folder = store.RUN / arm
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        completed = json.loads(marker.read_text())
        if completed["git"] != cfg["git"] or completed["arm"] != arm:
            raise ValueError("Wrong completed arm")
        for path, digest in completed["files"].items():
            if store.digest(folder / path) != digest:
                raise ValueError(f"Incomplete arm {arm} {path}")
        print("Skipping verified arm", arm)
        return json.loads((folder / "summary.json").read_text())
    torch.manual_seed(SEED)
    model = JointFields(fresh_marco(device), use_fields=arm == "joint", **BRANCH).to(
        device
    )
    init = fingerprint(model)
    print(
        arm,
        "initial visual SHA-256",
        init,
        "trainable",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if arm == "control":
        reference = json.loads((store.RUN / "joint" / "summary.json").read_text())
        if init != reference["initial_visual_sha256"]:
            raise ValueError("Initial visual parameters differ from the joint run")
    if (
        model.cut != 15
        or len(model.marco.dino.blocks) != 24
        or len(model.marco.upscale) != 2
    ):
        raise ValueError("Unexpected MARCO backbone or upsampling configuration")
    expected = 17882624 + (246201 if arm == "joint" else 0)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != expected:
        raise ValueError("Unexpected number of trainable MARCO parameters")
    epoch, score = fit(model, device, cfg, limit, folder)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    summary = evaluate(model, device, limit, epoch, score, folder)
    summary["initial_visual_sha256"] = init
    store.write(folder / "summary.json", summary)
    store.snapshot()
    store.write(
        marker,
        {
            "git": cfg["git"],
            "arm": arm,
            "files": {
                str(p.relative_to(folder)): store.digest(p)
                for p in folder.rglob("*")
                if p.is_file() and p.suffix != ".part"
            },
        },
    )
    store.snapshot()
    return summary


def paired(device, cfg, limit):
    # No weight sharing across arms. Test results never influence the second fit.
    joint = run_arm("joint", device, cfg, limit)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    control = run_arm("control", device, cfg, limit)
    if joint["initial_visual_sha256"] != control["initial_visual_sha256"]:
        raise ValueError("Different initializations")
    baseline = {
        name: dict(zip(["PCK@0.01", "PCK@0.05", "PCK@0.10"], vals, strict=True))
        for name, vals in E0.items()
    }
    summary = {
        "joint": joint,
        "control": control,
        "e0_e4_01": baseline,
        "joint_minus_control_pp": difference(joint["scores"], control["scores"]),
        "visual_only_minus_control_pp": difference(
            joint["visual_only_same_weights"], control["scores"]
        ),
        "joint_minus_E0_pp": difference(joint["scores"], baseline),
        "control_minus_E0_pp": difference(control["scores"], baseline),
    }
    store.write(store.RUN / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    store.snapshot(final=True)


def main():
    if store.RUN_ID != RUN_ID:
        raise RuntimeError(f"Specify {RUN_ID} through tools/molab.sh")
    store.check_run()
    if (store.RUN / "DONE.json").exists():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mem = torch.cuda.get_device_properties(device).total_memory / 2**30
    amp = torch.cuda.is_bf16_supported()
    cfg = {
        "git": store.git_sha(),
        "run": RUN_ID,
        "seed": SEED,
        "assets": store.ASSETS,
        "arms": ["joint", "control"],
        "initialization": "Independent fresh task models, identical initial visual weights. DINOv2 pretrained.",
        "teacher": "Independent EMA, one flow attempt per directed pair across training, at most 300 matches.",
        "branch": BRANCH,
        "solver": "block elimination",
        "epochs": EPOCHS,
        "train_size": TRAIN_SIZE,
        "eval_size": SIZE,
        "batch_pairs": BATCH,
        "bf16": amp,
        "visual_lr": VISUAL_LR,
        "field_lr": FIELD_LR,
        "strength_lr": 1e-3,
        "sigma": [3.5, 1.0],
        "sigma_warmup_steps": 1000,
        "sigma_decay_end": 12000,
        "gradient_clip_per_group": 0.1,
        "joint_weights": {
            "direct": 0.5,
            "fused": 0.5,
            "field": 0.25,
            "appearance": 4,
            "geometry": 4,
            "spread": 0.4,
        },
        "selection": "val PCK@0.05 per arm",
        "train": "SPair-71k/trn",
        "validation": "SPair-71k/val",
        "test": ["SPair-71k/test", "SPair-U"],
    }
    meta = store.RUN / "config.json"
    if meta.exists():
        if json.loads(json.dumps(cfg)) != json.loads(meta.read_text()):
            raise ValueError("A different configuration owns this run")
    else:
        store.write(meta, cfg)
    store.write(
        store.RUN / "environment.json",
        {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "python": sys.version,
            "gpu": torch.cuda.get_device_name(device),
            "memory_gib": round(mem, 1),
            "requirements": (store.ROOT / "tools/requirements.txt")
            .read_text()
            .splitlines(),
        },
    )
    store.snapshot()
    print(
        RUN_ID,
        "two independent one-stage fits (joint, control), epochs per arm",
        EPOCHS,
        "BF16",
        amp,
        "batch",
        BATCH,
    )
    paired(device, cfg, 36 if mem >= 48 else 10)


if __name__ == "__main__":
    main()
