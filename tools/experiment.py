"""Evaluation-only models and common pair protocol. No training and no target labels at inference."""

from collections import OrderedDict
import json
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from omegaconf import OmegaConf
from models.adapters import inject_adapters
from models.marco import MARCO
from util.geometry import regularise_coordinates
from .storage import DATA, FILES, ROOT, DIY, DINO

SP = DATA / "SPair-71k"
UNSEEN = DATA / "datasets" / "SPair-U" / "PairAnnotation" / "test"
SIZE = 840
MINING_SIZE = 630


def pairs(split):
    ids = (SP / "Layout/large" / f"{split}.txt").read_text().splitlines()
    if len(ids) != len(set(ids)) or len(ids) != {"test": 12234, "val": 5384}[split]:
        raise ValueError(f"Bad {split} split")
    u = {f.stem for f in UNSEEN.glob("*.json")} if split == "test" else set()
    if split == "test" and (len(u) != 8254 or not u.issubset(ids)):
        raise ValueError("Bad SPair-U alignment")
    return [
        (name, name in u) for name in sorted(ids, key=lambda k: (k.split(":")[-1], k))
    ]


def records(split, spec):
    name, has_u = spec
    a = json.loads((SP / "PairAnnotation" / split / (name + ".json")).read_bytes())
    b = None
    if has_u:
        b = json.loads((UNSEEN / (name + ".json")).read_bytes())
        for k in (
            "src_imname",
            "trg_imname",
            "src_imsize",
            "trg_imsize",
            "src_bndbox",
            "trg_bndbox",
            "category",
        ):
            if a[k] != b[k]:
                raise ValueError(f"Pair metadata mismatch {name} {k}")
    return a, b


def scale(row, side, size):
    return size / torch.tensor(row[side + "_imsize"][:2], dtype=torch.float32)


def coords(row, side, size):
    pts = torch.tensor(row[side + "_kps"]).float() * scale(row, side, size)
    return regularise_coordinates(pts, size, size, 1e-4)


def side_len(row, side, size):
    box = torch.tensor(row[side + "_bndbox"]).float()
    return ((box[2:] - box[:2]) * scale(row, side, size)).max().item()


def letterbox(row, side):
    w, h = row[side + "_imsize"][:2]
    s = SIZE / max(w, h)
    return s, torch.tensor([(SIZE - round(w * s)) // 2, (SIZE - round(h * s)) // 2])


def backbone(large, device):
    name = "dinov2_vitl14_reg" if large else "dinov2_vitb14"
    net = torch.hub.load(
        str(DATA / ("dinov2-" + DINO)), name, source="local", pretrained=False
    )
    wt = "dinov2_vitl14_reg4.pth" if large else "dinov2_vitb14.pth"
    net.load_state_dict(
        torch.load(FILES / wt, map_location="cpu", weights_only=True, mmap=True),
        strict=True,
    )
    return net.eval().to(device)


def fresh_marco(device):
    """Initialize only the general-purpose DINOv2 weights, never a SPair model."""
    cfg = OmegaConf.load(ROOT / "configs/model/marco.yaml")
    dino = backbone(True, device)
    inject_adapters(
        dino, range(*cfg.adaptformer_stages), dino.embed_dim, cfg.channel_factor
    )
    return MARCO(dino, dino.embed_dim, cfg).to(device)


def load_model(kind, device):
    if kind == "marco":
        model = fresh_marco(device)
        ckpt = torch.load(
            FILES / "marco_spair.pth", map_location="cpu", weights_only=True
        )
        model.load_state_dict(ckpt["model"], strict=True)
        return model.eval().to(device)
    if kind != "diy":
        raise ValueError(kind)
    path = DATA / ("DIY-SC-torchhub-" + DIY)
    sys.path.insert(0, str(path))
    from diy_sc.projection_network import AggregationNetwork

    adapter = AggregationNetwork(device=device, feature_dims=[768], projection_dim=768)
    weights = torch.load(
        path / "ckpts/0300_dino_spair/best.pth", map_location="cpu", weights_only=True
    )
    adapter.load_state_dict(weights, strict=True)
    return torch.nn.ModuleList([backbone(False, device), adapter]).eval().to(device)


class Features:
    """Cache each image per category, bounding GPU use independently of the number of pairs."""

    def __init__(self, kind, model, device, size=SIZE, limit=32):
        self.kind, self.model, self.device, self.size, self.limit = (
            kind,
            model,
            device,
            size,
            limit,
        )
        self.cache = OrderedDict()
        self.category = None

    def get(self, row, side):
        cat = row["category"]
        if self.category != cat:
            self.category = cat
            self.cache.clear()
        key = row[side + "_imname"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if len(self.cache) >= self.limit:
            self.cache.popitem(last=False)
        with Image.open(SP / "JPEGImages" / cat / key) as im:
            img = im.convert("RGB")
        if list(img.size) != row[side + "_imsize"][:2]:
            raise ValueError("Unexpected image size")
        if self.kind == "diy":
            s, pad = letterbox(row, side)
            canvas = Image.new("RGB", (SIZE, SIZE))
            canvas.paste(
                img.resize(
                    tuple(round(v * s) for v in img.size), Image.Resampling.LANCZOS
                ),
                tuple(pad.tolist()),
            )
            img = canvas
        else:
            img = img.resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = TF.normalize(
            TF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        )[None].to(self.device)
        if self.kind == "fields":
            feat = self.model.encode(x)
            if not all(torch.isfinite(t).all() for t in feat):
                raise ArithmeticError("Invalid field features")
            self.cache[key] = feat
            return feat
        if self.kind == "marco":
            m = self.model
            feat = m.upscale(m.dino.get_intermediate_layers(x, n=1, reshape=True)[0])[0]
        else:
            dino, adapter = self.model
            # DIY-SC uses raw block 11 patch tokens before the final LayerNorm.
            raw = dino.get_intermediate_layers(x, n=1, reshape=True, norm=False)[0]
            feat = F.normalize(adapter(raw)[0], dim=0)
        if not torch.isfinite(feat).all():
            raise ArithmeticError("Invalid features")
        self.cache[key] = feat
        return feat


def diy_predict(a, b, source, row):
    # Equivalent to DIY-SC soft evaluation restricted to queried rows, temperature .02, window +/- 7.
    size = a.shape[-1]
    stride = SIZE // size
    s, pad = letterbox(row, "src")
    xy = (source / scale(row, "src", SIZE) * s + pad).to(a.device)
    ix, iy = (xy / stride).long().clamp(0, size - 1).T
    logits = a[:, iy, ix].T @ b.flatten(1)
    peak = logits.argmax(1)[:, None]
    pos = torch.arange(size * size, device=a.device)
    window = (((pos % size) - (peak % size)).abs() <= 7) & (
        ((pos // size) - (peak // size)).abs() <= 7
    )
    prob = (logits * window / 0.02).softmax(1)
    centers = torch.stack([pos % size, pos // size], 1).float() * stride + stride // 2
    pred = (prob @ centers).cpu()
    s, pad = letterbox(row, "trg")
    return (pred - pad) / s * scale(row, "trg", SIZE)


def predict(features, row, points):
    a, b = (features.get(row, side) for side in ("src", "trg"))
    if features.kind == "diy":
        return diy_predict(a, b, points, row)
    model = features.model
    size = (features.size,) * 2
    if features.kind == "fields":
        joint, visual = model.score(a, b, points[None].to(a[0].device), features.size)
        output = model.marco.predict_from_logits(torch.cat((joint, visual)), size).cpu()
        if not torch.isfinite(output).all():
            raise ArithmeticError("Non-finite field prediction")
        return output[0], output[1]
    desc = model.sample_descriptors(a[None], points[None].to(a.device), size)
    logits = torch.bmm(desc, b.flatten(1)[None]).reshape(1, len(points), *b.shape[-2:])
    return model.predict_from_logits(logits, size)[0].cpu()


def evaluate_pair(features, spec):
    row, u = records("test", spec)
    src = coords(row, "src", SIZE)
    query = torch.cat((src, coords(u, "src", SIZE))) if u else src
    pred = predict(features, row, query)
    if features.kind == "fields":
        pred, visual = pred
    if not torch.isfinite(pred).all():
        raise ArithmeticError(spec[0])
    result = {
        "id": spec[0],
        "category": row["category"],
        "view": row["viewpoint_variation"],
        "occlusion": row["occlusion"],
        "scale_change": row["scale_variation"],
        "truncation": row["truncation"],
    }
    for part, ref, output in [
        ("old", row, pred[: len(src)]),
        ("new", u, pred[len(src) :]),
    ]:
        if not ref:
            continue
        gt = coords(ref, "trg", SIZE)
        delta = output - gt
        err = delta.norm(dim=-1) / side_len(row, "trg", SIZE)
        result[part] = err.tolist()
        result[part + "_pred_xy"] = output.tolist()
        if features.kind == "fields":
            v = visual[: len(src)] if part == "old" else visual[len(src) :]
            result[part + "_visual"] = (
                (v - gt).norm(dim=-1) / side_len(row, "trg", SIZE)
            ).tolist()
            result[part + "_visual_pred_xy"] = v.tolist()
        if features.kind == "diy":
            # Also report PCK in original (aspect-preserving) geometry.
            delta = delta / scale(row, "trg", SIZE)
            box = torch.tensor(row["trg_bndbox"])
            result[part + "_native"] = (
                delta.norm(dim=-1) / (box[2:] - box[:2]).max()
            ).tolist()
    if u:
        dist = torch.cdist(query[len(src) :], src).amin(dim=1) / side_len(
            row, "src", SIZE
        )
        result["distance"] = dist.tolist()
    return result
