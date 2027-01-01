"""Shuffle directed pairs and reuse repeated images without dropping queries."""

import json
import random

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from .experiment import SP


def read_train(*, scales=None):
    base = SP / "PairAnnotation" / "trn"
    ids = (SP / "Layout/large/trn.txt").read_text().splitlines()
    if len(ids) != 53340 or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or repeated train pairs")
    keys = {}
    pairs = []

    def lookup(row, side):
        key = (row["category"], row[side + "_imname"])
        return keys.setdefault(key, len(keys))

    def xy(row, s):
        w, h = row[s + "_imsize"][:2]
        return [(x / w, y / h) for x, y in row[s + "_kps"]]

    for name in ids:
        row = json.loads((base / (name + ".json")).read_bytes())
        links = list(zip(xy(row, "src"), xy(row, "trg"), strict=True))
        if not links:
            raise ValueError(name)
        a, b = lookup(row, "src"), lookup(row, "trg")
        pairs.append((a, b, links))
        if scales is not None:
            lengths = []
            for side in ("src", "trg"):
                w, h = row[side + "_imsize"][:2]
                x, y, u, v = row[side + "_bndbox"]
                lengths.append(max((u - x) / w, (v - y) / h))
            scales[a, b] = tuple(lengths)
    if sum(len(v) for a, b, v in pairs) != 371616:
        raise ValueError("Unexpected point count")
    return list(keys), pairs


def plan(pairs, epoch, epochs, seed, batch_size=12):
    """Random pairs across classes. Attempt each directed pair once for flow.

    Both arms get identical batches and candidate IDs. The first k pairs of
    each batch are candidates. Rebuild this schedule exactly on epoch resume.
    """
    if not 1 <= epoch <= epochs or not pairs or batch_size < 1:
        raise ValueError("Bad plan")
    ids = list(range(len(pairs)))
    random.Random(seed).shuffle(ids)
    selected = ids[epoch - 1 :: epochs]
    picked = set(selected)
    rest = [i for i in ids if i not in picked]
    rng = random.Random(seed + epoch)
    rng.shuffle(selected)
    rng.shuffle(rest)
    count = (len(ids) + batch_size - 1) // batch_size
    # Balanced counts, including a short last batch on a smoke dataset.
    start = 0
    pos = 0
    result = []
    for i in range(count):
        n = min(batch_size, len(ids) - i * batch_size)
        # Cumulative quotas also work when the final batch has a single slot.
        stop = (i * batch_size + n) * len(selected) // len(ids)
        group = selected[pos:stop]
        pos = stop
        end = start + n - len(group)
        result.append(([pairs[j] for j in group + rest[start:end]], len(group)))
        start = end
    rng.shuffle(result)
    return result


def pack(batch, device, size=None):
    # Pack queries once by source (for sampling) and once by target (for GEMM).
    names = sorted({i for a, b, _ in batch for i in (a, b)})
    order = {i: j for j, i in enumerate(names)}
    src = [[] for i in names]
    dst = [[] for i in names]
    for a, b, links in batch:
        i, j = order[a], order[b]
        for p, q in links:
            dst[j].append((i, len(src[i]), *q))
            src[i].append(p)
    n = max(map(len, src))
    m = max(map(len, dst))
    source = torch.tensor(
        [s + [(0, 0)] * (n - len(s)) for s in src], device=device, dtype=torch.float32
    )
    targets = torch.tensor(
        [s + [(-1, 0, 0, 0)] * (m - len(s)) for s in dst],
        device=device,
        dtype=torch.float32,
    )
    idx = (targets[:, :, 0] * n + targets[:, :, 1]).long().clamp_min(0)
    xy = targets[:, :, 2:]
    if size is not None:
        # Mirror SPairDataset.get_points. Inputs to sample are fractions of size.
        source = (source * size).clamp(1e-4, size - 1 - 1e-4) / size
        xy = (xy * size).clamp(1e-4, size - 1 - 1e-4) / size
    return names, source, idx, xy, targets[:, :, 0] >= 0


def sample(x, source, idx):
    n = x.size(-1)
    # Same source convention as MARCO.sample_descriptors, normalised before resize.
    grid = (source * n * (2 / (n - 1)) - 1).unsqueeze(2)
    features = F.grid_sample(
        x.float(), grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return features.squeeze(-1).transpose(1, 2).reshape(-1, x.size(1))[idx]


def normalize(x):
    return (
        x.float() / 255
        - x.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[None, :, None, None]


@torch.no_grad()
def precache(model, keys, res, device, amp, chunk):
    print(
        f"Building frozen prefix cache for {len(keys)} train images at {res}px. Local session only."
    )
    rgb = torch.empty(len(keys), 3, res, res, dtype=torch.uint8, device=device)
    cache = None
    for start in range(0, len(keys), chunk):
        images = []
        for cat, key in keys[start : start + chunk]:
            with Image.open(SP / "JPEGImages" / cat / key) as im:
                images.append(
                    pil_to_tensor(
                        im.convert("RGB").resize((res, res), Image.Resampling.BILINEAR)
                    )
                )
        pos = slice(start, start + len(images))
        rgb[pos] = torch.stack(images).to(device)
        with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
            tokens = model.prefix(normalize(rgb[pos]))
        if cache is None:
            cache = torch.empty(
                len(keys),
                *tokens.shape[1:],
                device=device,
                dtype=torch.bfloat16 if amp else tokens.dtype,
            )
        cache[pos] = tokens
        if start == 0 or (start // chunk) % 20 == 0 or pos.stop == len(keys):
            print(f"Frozen prefix {pos.stop}/{len(keys)}")
    return rgb, cache
