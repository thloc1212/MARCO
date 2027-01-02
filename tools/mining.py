"""E3. Probe the released MARCO flow miner on validation with withheld landmarks."""

from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import QhullError

from util import flow
from util.geometry import scale_keypoints_to_featmap

from .experiment import MINING_SIZE, SP, coords, records, side_len

# VOC mask indices as in datasets/spair.py, including the two classes absent in SPair.
VOC = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def get_mask(row, side):
    image = row[side + "_imname"].rsplit(".", 1)[0]
    with Image.open(SP / "Segmentation" / row["category"] / (image + ".png")) as img:
        mask = torch.tensor(np.array(img) == VOC.index(row["category"]))
    return F.interpolate(
        mask.float()[None, None], size=(MINING_SIZE,) * 2, mode="nearest"
    )[0, 0].bool()


def partition(row):
    """Same landmark IDs are held out in both pair directions."""
    ids = row["kps_ids"]
    key = "|".join([row["category"]] + sorted([row["src_imname"], row["trg_imname"]]))
    rank = sorted(
        range(len(ids)), key=lambda i: sha256(f"17|{key}|{ids[i]}".encode()).digest()
    )
    n = max(1, len(rank) // 3)
    return sorted(rank[n:]), sorted(rank[:n])


def feature_masks(fmaps, masks):
    return F.interpolate(
        masks[None].float(), fmaps.shape[-2:], mode="bilinear", align_corners=True
    )[0].bool()


def mine(
    fmaps,
    masks,
    anchors,
    *,
    training=False,
    candidates=False,
    return_accepted=False,
    matches=None,
):
    """No hidden coordinates can enter this function, including as Delaunay constraints."""
    h, w = masks.shape[-2:]
    grid = fmaps.shape[-2:]
    small = feature_masks(fmaps, masks)
    scaled = scale_keypoints_to_featmap(anchors, (h, w), grid).clone()
    if not small[0].any() or not small[1].any():
        return "empty_mask", None
    try:
        dense = flow.compute_dense_flow(
            fmaps, small, keypoints=scaled, batched_affine=training, matches=matches
        )
    except QhullError:
        return "degenerate_geometry", None
    except ValueError as e:
        if e.args:
            raise
        return "insufficient_matches", None
    dense = flow.upsample_flow(dense, (h, w))
    rgb = flow.flow_to_hsv(dense, masks[0])
    valid = rgb.float().norm(dim=-1) > 0
    pixels = rgb[valid] / 255.0
    if len(pixels) < 300:
        return "insufficient_flow", None
    labels = flow.kmeans_bic(pixels, k_init=7, k_min=3)
    good = flow.filter_clusters_by_keypoints(dense, valid, labels, anchors)
    if training and not candidates and not return_accepted:
        return "ok", flow.collect_matches(dense, valid, labels, good, masks)
    before = flow.collect_matches(
        dense, valid, labels, torch.unique(labels).tolist(), masks
    )
    after = flow.collect_matches(dense, valid, labels, good, masks)
    # A source pixel occurs at most once. Compare membership at identical source positions.
    target = torch.full((h, w, 2), -1, dtype=torch.int32, device=dense.device)
    keep = torch.zeros_like(valid)
    for output, table in [(before, target), (after, keep)]:
        x, y = output[0].long().T
        table[y, x] = output[1].int() if table.ndim == 3 else True
    # The official filter dilates each source cluster by 10 pixels (a 21x21
    # square). The reverse lookup here is equivalent and separates rejection
    # for zero source support from a failed destination consistency test.
    grid_ids = torch.full((h, w), -1, dtype=torch.long, device=valid.device)
    grid_ids[valid] = labels.long()
    offsets = torch.arange(-10, 11, device=valid.device)
    ax, ay = anchors[0].round().long().T
    cx = (ax[:, None, None] + offsets[None, None, :]).clamp(0, w - 1)
    cy = (ay[:, None, None] + offsets[None, :, None]).clamp(0, h - 1)
    supported = grid_ids[cy, cx].unique()
    missing_anchor = ~torch.isin(grid_ids, supported)
    bank = (target, keep, before.shape[1], after.shape[1], missing_anchor)
    # Keep the original cluster order for a seed-matched MARCO sample.
    return "ok", (bank, after) if return_accepted else bank


def probe(features, spec):
    row, _ = records("val", spec)
    visible, hidden = partition(row)
    result = {
        "id": spec[0],
        "category": row["category"],
        "hidden_ids": [],
        "before_px": 0,
        "kept_px": 0,
        "raw": [],
        "keep": [],
        "distance": [],
        "missing_anchor": [],
    }
    if not visible:
        return dict(result, status="singleton")
    points = torch.stack([coords(row, side, MINING_SIZE) for side in ("src", "trg")])
    anchors = points[:, visible]
    result.update(
        hidden_ids=[row["kps_ids"][i] for i in hidden],
        raw=[None] * len(hidden),
        keep=[False] * len(hidden),
        missing_anchor=[False] * len(hidden),
        distance=(
            torch.cdist(points[0, hidden], anchors[0]).amin(1)
            / side_len(row, "src", MINING_SIZE)
        ).tolist(),
    )
    feat = torch.stack([features.get(row, s) for s in ("src", "trg")])
    masks = torch.stack([get_mask(row, s) for s in ("src", "trg")]).to(feat.device)
    status, details = mine(feat, masks, anchors.to(feat.device))
    result["status"] = status
    if details is None:
        return result
    target, kept, n_before, n_kept, missing_anchor = details
    x, y = points[0, hidden].round().long().to(feat.device).T
    pred = target[y, x].cpu().float()
    err = (pred - points[1, hidden]).norm(dim=1) / side_len(row, "trg", MINING_SIZE)
    result.update(
        before_px=n_before,
        kept_px=n_kept,
        raw=[float(e) if x >= 0 else None for x, e in zip(pred[:, 0], err)],
        keep=kept[y, x].tolist(),
        missing_anchor=missing_anchor[y, x].tolist(),
    )
    return result
