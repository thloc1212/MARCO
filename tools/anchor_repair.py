"""Conservative corrections of the original MARCO dense supervision, training only."""

import torch

from util.flow import image_matches

from . import anchor_quality as aq
from .mining import feature_masks, mine

RUN_ID = "anchor-repair-01"
DISTANCE = 0.10


@torch.no_grad()
def exchange(logits, far, n, step):
    """Inputs are independently shuffled accepts then rejects, all from ONE pair."""
    idx = torch.arange(n, device=logits.device)
    if step <= aq.WARMUP or len(logits) == n:
        return idx
    for band in (False, True):
        drop = ((logits[:n] < 0) & (far[:n] == band)).nonzero().flatten()
        add = ((logits[n:] >= 0) & (far[n:] == band)).nonzero().flatten()
        k = min(len(drop), len(add))
        idx[drop[:k]] = n + add[:k]
    return idx


class RepairTeacher(aq.QualityTeacher):
    def begin(self):
        super().begin()
        self.swaps = self.counts.new_zeros(4)

    def metrics(self):
        stats = super().metrics()
        active, doubtful, far_changes, changed_pairs = self.swaps.tolist()
        return dict(
            stats,
            eligible_after_warmup=int(active),
            low_score_accepted=int(doubtful),
            far_exchanged=int(far_changes),
            changed_pairs=int(changed_pairs),
            exchange_pct=round(100 * stats["from_rejected"] / max(active, 1), 4),
        )

    def supervise_head(self, maps, masks, matches, xy, scales, seed, head):
        # Separate flow interpolation and filtering. Neither the full flow nor its
        # keep decisions can be used to construct a held-out training example.
        if xy.size(1) < 2:
            return
        rng = torch.Generator(device=xy.device).manual_seed(seed + 10000000)
        visible, hidden = aq.split_links(xy, rng)
        self.counts[0] += hidden.size(1)
        _, masked = mine(
            maps, masks, visible, training=True, candidates=True, matches=matches
        )
        if masked is None:
            return
        pts, feats, ok = aq.evidence(
            maps, masks, visible, scales, masked, hidden[0].round()
        )
        self.observe(pts, feats, head(feats).flatten(), ok, hidden, scales)

    def supervision(self, maps, masks, matches, xy, scales, generator, head, step):
        _, result = mine(
            maps, masks, xy, training=True, return_accepted=True, matches=matches
        )
        if result is None:
            return None
        bank, accepted = result
        if accepted.shape[1] < 100:
            return None

        def sample(count, limit):
            return torch.randperm(count, generator=generator, device=xy.device)[:limit]

        # First draw matches OnlineTeacher, even when a repair is impossible.
        base = accepted[:, sample(accepted.size(1), aq.LIMIT)].float()
        n = base.size(1)
        rejected = ((bank[0][..., 0] >= 0) & ~bank[1]).nonzero().flip(1)
        extra = rejected[sample(len(rejected), aq.LIMIT * aq.RIVALS - n)]
        pts, feats, _ = aq.evidence(
            maps, masks, xy, scales, bank, torch.cat([base[0], extra.float()])
        )
        far = feats[:, 0] > DISTANCE
        logits = head(feats).flatten()
        idx = exchange(logits, far, n, step)
        changed = idx >= n
        total = feats.new_tensor(n)
        distant = far[idx].sum()
        self.counts[5:] += torch.stack([total, changed.sum(), distant, distant])
        if step > aq.WARMUP:
            self.swaps += torch.stack(
                [
                    total,
                    (logits[:n] < 0).sum(),
                    (changed & far[idx]).sum(),
                    changed.any(),
                ]
            )
        # None follows the unweighted MARCO loss path, with no second confidence factor.
        return pts[:, idx], None

    @torch.no_grad()
    def targets(self, pair, cache, masks, amp, generator, head, step):
        a, b, links = pair
        size = masks.size(-1)
        xy = (
            cache.new_tensor(links, dtype=torch.float32).transpose(0, 1) * size
        ).clamp(1e-4, size - 1 - 1e-4)
        scales = tuple(v * size for v in self.scales[a, b])
        with torch.autocast(cache.device.type, enabled=amp, dtype=torch.bfloat16):
            maps = self.net.marco.upscale(self.net.suffix(cache[[a, b]])).float()
        masks = masks[[a, b]]
        try:
            matches = image_matches(maps, feature_masks(maps, masks))
        except ValueError as exc:
            if exc.args:
                raise
            if xy.size(1) > 1:
                self.counts[0] += max(1, xy.size(1) // 3)
            return None
        result = self.supervision(
            maps, masks, matches, xy, scales, generator, head, step
        )
        self.supervise_head(
            maps, masks, matches, xy, scales, generator.initial_seed(), head
        )
        return result
