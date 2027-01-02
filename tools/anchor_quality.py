"""Train-only estimation of correspondence reliability from withheld annotations."""

import torch
from torch import nn
from torch.nn import functional as F

from .field_teacher import OnlineTeacher
from .mining import mine

FEATURES = 14
REPLAY = 2048
LIMIT = 300
RIVALS = 4
WARMUP = 1000
LR = 1e-3


def predictor():
    return nn.Sequential(
        nn.Linear(FEATURES, 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )


def split_links(links, generator):
    """Only the visible subset goes to interpolation and cluster selection."""
    n = links.shape[1]
    k = max(1, n // 3) if n > 1 else 0
    order = torch.randperm(n, device=links.device, generator=generator)
    return links[:, order[k:]], links[:, order[:k]]


@torch.no_grad()
def evidence(maps, masks, anchors, scales, bank, source):
    """Look up raw matches, including rejects. There is no query target argument."""
    table, kept, before, after, missing = bank
    size = masks.size(-1)
    x, y = source.long().T
    target = table[y, x].float()
    valid = target[:, 0] >= 0
    pts = torch.stack((source.float(), target.clamp_min(0)))
    side = maps.new_tensor(scales, dtype=torch.float32).clamp_min(1)
    # Source and proposed destination distances to the visible supports.
    rel = torch.cdist(pts, anchors) / side[:, None, None]
    ds, dt = rel.amin(2)
    src_id = rel[0].argmin(1, keepdim=True)
    tgt_id = rel[1].argmin(1, keepdim=True)
    excess_t = rel[1].gather(1, src_id).flatten() - dt
    excess_s = rel[0].gather(1, tgt_id).flatten() - ds
    grid = (2 * pts / (size - 1) - 1).unsqueeze(2)
    desc = F.grid_sample(maps.float(), grid, align_corners=True)[:, :, :, 0]
    desc = F.normalize(desc, dim=1, eps=1e-6)
    sim = (desc[0] * desc[1]).sum(0)
    # Independently query in both directions from the proposal itself. The
    # reverse query uses the predicted target, never the annotated target.
    n = min(45, maps.shape[-1])
    coarse = F.adaptive_avg_pool2d(maps.float(), n)
    support = F.adaptive_max_pool2d(masks.float()[:, None], n).flatten(1).bool()
    keys = F.normalize(coarse.flatten(2), dim=1, eps=1e-6)
    scores = desc.transpose(1, 2) @ keys.flip(0)
    scores.masked_fill_(~support.flip(0)[:, None], -2)
    values, indices = scores.topk(2, dim=2)
    peak = indices[:, :, 0]
    xy = (torch.stack((peak % n, peak // n), dim=-1).float() + 0.5) * (size / n) - 0.5
    gap = values[:, :, 0] - values[:, :, 1]
    discrepancy = (xy - pts.flip(0)).norm(dim=2) / side.flip(0)[:, None]
    features = torch.stack(
        (
            ds,
            dt,
            excess_t,
            excess_s,
            kept[y, x].float(),
            missing[y, x].float(),
            torch.full_like(ds, after / max(1, before)),
            sim,
            values[0, :, 0],
            values[1, :, 0],
            gap[0],
            gap[1],
            discrepancy[0],
            discrepancy[1],
        ),
        dim=1,
    )
    return pts, features, valid


def labels(pts, hidden_targets, target_side):
    return ((pts[1] - hidden_targets).norm(dim=1) <= 0.05 * target_side).float()


@torch.no_grad()
def choose(features, logits, step):
    """A random candidate pool sorted by support distance, one winner per block.
    The number of winners at any distance cutoff differs by at most one from
    proportional allocation. No global confidence ranking can crowd out far bins.
    """
    n = features.shape[0]
    k = min(n, LIMIT)
    order = features[:, 0].argsort(stable=True)
    q = logits.sigmoid()
    mix = min(1.0, step / WARMUP)
    score = (1 - mix) * features[:, 4] + mix * q
    group = torch.arange(n, device=order.device) * k // n
    best = score.new_full((k,), -1)
    best.scatter_reduce_(0, group, score[order], reduce="amax")
    winners = torch.where(
        score[order] == best[group], torch.arange(n, device=order.device), n
    )
    pick = group.new_full((k,), n)
    pick.scatter_reduce_(0, group, winners, reduce="amin")
    idx = order[pick]
    # Bounded soft influence inside each pair. Preserve the previous dense loss scale.
    w = score[idx].clamp_min(0.05)
    return idx, w / w.mean()


class QualityTeacher(OnlineTeacher):
    """EMA visual teacher plus a separate, online student-side quality head."""

    def __init__(self, student):
        super().__init__(student)
        self.scales = {}
        self.replay = next(student.quality.parameters()).new_empty((0, FEATURES + 1))
        self.begin()

    def begin(self):
        self.counts = self.replay.new_zeros(9, dtype=torch.float64)

    def state(self):
        return {"ema": super().state(), "replay": self.replay.detach().cpu().clone()}

    def restore(self, state):
        super().restore(state["ema"])
        self.replay = state["replay"].to(self.replay.device)

    def quality_loss(self, head, step):
        if not len(self.replay):
            return None
        rng = torch.Generator(device=self.replay.device).manual_seed(9351 + step)
        idx = torch.randperm(
            len(self.replay), device=self.replay.device, generator=rng
        )[:128]
        rows = self.replay[idx]
        return F.binary_cross_entropy_with_logits(
            head(rows[:, :-1]).flatten(), rows[:, -1]
        )

    @torch.no_grad()
    def targets(self, pair, cache, masks, amp, generator, head, step):
        a, b, links = pair
        size = masks.size(-1)
        xy = (
            cache.new_tensor(links, dtype=torch.float32).transpose(0, 1) * size
        ).clamp(1e-4, size - 1 - 1e-4)
        visible, hidden = split_links(xy, generator)
        scales = tuple(v * size for v in self.scales[a, b])
        with torch.autocast(cache.device.type, enabled=amp, dtype=torch.bfloat16):
            maps = self.net.marco.upscale(self.net.suffix(cache[[a, b]])).float()
        masks = masks[[a, b]]
        _, bank = mine(maps, masks, visible, training=True, candidates=True)
        self.counts[0] += hidden.size(1)
        if bank is None:
            return None
        candidates = (bank[0][:, :, 0] >= 0).nonzero().flip(1)
        if not len(candidates):
            return None
        pool = candidates[
            torch.randperm(len(candidates), device=maps.device, generator=generator)[
                : LIMIT * RIVALS
            ]
        ]
        n = len(pool)
        points, feats, valid = evidence(
            maps,
            masks,
            visible,
            scales,
            bank,
            torch.cat([pool, hidden[0].round().long()]),
        )
        logits = head(feats).flatten()
        # Make every decision before looking at any held-out target.
        idx, weights = choose(feats[:n], logits[:n], step)
        self.observe(points[:, n:], feats[n:], logits[n:], valid[n:], hidden, scales)
        if n < 100:
            return None
        far = feats[:, 0] > 0.10
        self.counts[5:] += torch.stack(
            [
                weights.new_tensor(len(idx)),
                (1 - feats[idx, 4]).sum(),
                far[idx].float().sum(),
                (weights * far[idx]).sum(),
            ]
        )
        return points[:, idx], weights

    @torch.no_grad()
    def observe(self, points, feats, logits, ok, hidden, scales):
        hit = labels(points, hidden[1], scales[1])[ok]
        probes = feats[ok]
        p = logits[ok].sigmoid()
        self.replay = torch.cat(
            [self.replay, torch.cat([probes, hit[:, None]], dim=1)]
        )[-REPLAY:]
        self.counts[1:5] += torch.stack(
            [
                ok.sum().float(),
                hit.sum(),
                ((p - hit) ** 2).sum(),
                ((probes[:, 4] - hit) ** 2).sum(),
            ]
        )

    def metrics(self):
        hidden, n, correct, brier, hard, total, recovered, far, far_mass = (
            self.counts.tolist()
        )
        return {
            "hidden": int(hidden),
            "available": int(n),
            "positive": int(correct),
            "online_brier": brier / max(1, n),
            "hard_filter_brier": hard / max(1, n),
            "dense_selected": int(total),
            "from_rejected": int(recovered),
            "far_selected": int(far),
            "far_weight_fraction": far_mass / max(1, total),
        }
