"""Single SPair fit with masked-anchor evaluation of dense supervision."""

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from models.fields import JointFields

from . import anchor_quality as aq
from . import anchor_repair as repair
from . import storage as store
from .experiment import SIZE, fresh_marco
from .quality_comparison import comparison, rows
from .quality_eval import assess
from .repair_report import compare_saved
from .train_fields import (
    BATCH,
    E0,
    EPOCHS,
    SEED,
    TRAIN_SIZE,
    VISUAL_LR,
    difference,
    evaluate,
    fingerprint,
    fit,
)

RUN_ID = "anchor-quality-01"
EPOCH_LIMIT = 7
REFERENCE = "fields-paired-02"
REF_GIT = "a9424ad94e5dc66660133ef6e28ea49cd907f37b"
REF_INITIAL = "6341801a5abdcc71dbbcd7207d3f0395fec53cdb15d26eab0fc54678483c32ae"
REF_BEST = "1a7cc4b6fc34902de60ed66b84ebf1b8fa7675a2e0db15e1303c0ec4963d7e7b"


def reference(model, device, limit):
    """Read the old winner only after this run has selected and tested its own weights.
    No old training state is modified. Reuse existing test scores when available.
    """
    folder = store.RUN / "reference"
    folder.mkdir(exist_ok=True)
    path = folder / "summary.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    root = store.REMOTE + "/runs/spair/" + REFERENCE + "/control"
    with tempfile.TemporaryDirectory(dir=store.RUN.parent) as tmp:
        best = Path(tmp) / "best.pt"
        try:
            store.rc(
                "copy",
                root,
                tmp,
                "--include",
                "/summary.json",
                "--include",
                "/complete.json",
            )
            saved = Path(tmp) / "summary.json"
            marker = Path(tmp) / "complete.json"
            if saved.exists() and marker.exists():
                check = json.loads(marker.read_bytes())
                if (
                    check["git"] == REF_GIT
                    and check["files"]["best.pt"] == REF_BEST
                    and check["files"]["summary.json"] == store.digest(saved)
                ):
                    control = json.loads(saved.read_bytes())
                    store.write(path, control)
                    return control
            store.rc("copyto", root + "/best.pt", str(best), "--checksum")
        except subprocess.CalledProcessError:
            print("Reference unavailable. Keeping the new run and E0 comparison.")
            return None
        if store.digest(best) != REF_BEST:
            print("Previous winner changed. Skipping unmatched reference.")
            return None
        prior = torch.load(best, map_location="cpu", weights_only=True)
        if (
            prior["arm"] != "control"
            or prior["git"] != REF_GIT
            or prior["epoch"] != 2
            or prior["score"] != 78.57979
        ):
            raise RuntimeError("Unexpected control checkpoint")
        del model.quality
        model.restore_trainable(prior["weights"])
    model.eval()
    result = evaluate(model, device, limit, prior["epoch"], prior["score"], folder)
    store.write(path, result)
    return result


def main():
    repairing = store.RUN_ID == repair.RUN_ID
    if not repairing and store.RUN_ID != RUN_ID:
        raise RuntimeError("Launch through tools/molab.sh all spair " + RUN_ID)
    store.check_run()
    if (store.RUN / "DONE.json").exists():
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16 CUDA GPU")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mem = torch.cuda.get_device_properties(device).total_memory / 2**30
    limit = 36 if mem >= 48 else 10
    torch.manual_seed(SEED)
    model = JointFields(fresh_marco(device), use_fields=False).to(device)
    init = fingerprint(model)
    if (
        init != REF_INITIAL
        or sum(p.numel() for p in model.parameters() if p.requires_grad) != 17882624
    ):
        raise RuntimeError(
            "MARCO initialization differs from the saved seed-17 control"
        )
    model.quality = aq.predictor().to(device)
    cfg = {
        "git": store.git_sha(),
        "run": store.RUN_ID,
        "assets": store.ASSETS,
        "seed": SEED,
        "stages": 1,
        "initialization": "DINOv2 ViT-L/14 reg4 + fresh MARCO task weights and quality head",
        "initial_visual_sha256": init,
        "reference_sha256": REF_BEST,
        "train_size": TRAIN_SIZE,
        "eval_size": SIZE,
        "batch_pairs": BATCH,
        "fit_epochs": EPOCH_LIMIT,
        "mining_plan_epochs": EPOCHS,
        "bf16": True,
        "visual_lr": VISUAL_LR,
        "quality_lr": aq.LR,
        "trainable_visual": 17882624,
        "trainable_quality": sum(p.numel() for p in model.quality.parameters()),
        "loss": "sparse CE + weighted dense L2 + detached-input reliability BCE",
        "candidate_limit": aq.LIMIT * aq.RIVALS,
        "selected_limit": aq.LIMIT,
        "replay": aq.REPLAY,
        "filter_warmup_steps": aq.WARMUP,
        "selection": "SPair validation PCK@0.05",
        "test": ["SPair-71k", "SPair-U"],
    }
    if repairing:
        cfg.pop("reference_sha256")
        cfg.update(
            loss="sparse CE + unweighted dense L2 + detached-input reliability BCE",
            dense_anchors="all training annotations",
            exchange="within pair and distance band, low accept for high reject",
            distance_fraction=repair.DISTANCE,
            probability_threshold=0.5,
        )
    path = store.RUN / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != json.loads(json.dumps(cfg)):
        raise ValueError("Use the original run config")
    store.write(path, cfg)
    store.write(
        store.RUN / "environment.json",
        {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "memory_gib": round(mem, 1),
            "python": sys.version,
            "requirements": (store.ROOT / "tools/requirements.txt")
            .read_text()
            .splitlines(),
        },
    )
    print(
        store.RUN_ID,
        "+ MARCO, one fit, no fields.",
        cfg["trainable_visual"],
        "+",
        cfg["trainable_quality"],
        "parameters, epochs",
        EPOCH_LIMIT,
        "batch",
        BATCH,
    )
    store.snapshot()
    folder = store.RUN / "quality"
    folder.mkdir(exist_ok=True)
    epoch, score = fit(model, device, cfg, limit, folder)
    gc.collect()
    torch.cuda.empty_cache()
    path = folder / "summary.json"
    if path.exists():
        result = json.loads(path.read_bytes())
    else:
        result = evaluate(model, device, limit, epoch, score, folder)
        store.write(path, result)
        store.snapshot()
    audit = assess(model, folder, device, limit)
    print("Held-out anchor validation", audit)
    store.snapshot()
    baseline = {
        k: dict(zip(["PCK@0.01", "PCK@0.05", "PCK@0.10"], v, strict=True))
        for k, v in E0.items()
    }
    if repairing:
        summary = {
            "repair": result,
            "validation_probes": audit,
            "E0": baseline,
            "repair_minus_E0_pp": difference(result["scores"], baseline),
            "comparisons": compare_saved(folder, result["scores"], difference),
        }
        store.write(store.RUN / "summary.json", summary)
        print("Repair PCK@0.05, SPair-71k and SPair-U unseen")
        for key in ("spair", "unseen"):
            print(
                key,
                result["scores"][key]["PCK@0.05"],
                "vs E0 (pp)",
                summary["repair_minus_E0_pp"][key]["PCK@0.05"],
            )
            for label, ref in summary["comparisons"].items():
                metric = "old" if key == "spair" else "new"
                print("vs", label, ref["paired"][metric + "@0.05"])
        store.snapshot(final=True)
        return
    control = reference(model, device, limit)
    summary = {
        "quality": result,
        "validation_probes": audit,
        "control": control,
        "control_source": REFERENCE + "/control, first seven epochs",
        "E0": baseline,
        "quality_minus_E0_pp": difference(result["scores"], baseline),
    }
    if control:
        summary["quality_minus_control_pp"] = difference(
            result["scores"], control["scores"]
        )
        ref_rows = rows(store.RUN / "reference")
        if len(ref_rows) == 12234:
            summary["paired_control"] = comparison(rows(folder), ref_rows)
        else:
            print(
                "Paired interval omitted because the saved control lacks complete test shards."
            )
    store.write(store.RUN / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    store.snapshot(final=True)


if __name__ == "__main__":
    main()
