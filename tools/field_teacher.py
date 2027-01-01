"""Online MARCO self-distillation. The teacher tracks the current visual model."""

import copy

import torch
from torch.nn import functional as F

from util.losses import SoftArgmaxL2Loss

from .mining import get_mask, mine


def train_masks(keys, size, device):
    bank = torch.empty(len(keys), size, size, dtype=torch.bool, device=device)
    for i, (cat, name) in enumerate(keys):
        mask = get_mask({"category": cat, "src_imname": name}, "src")
        if mask.shape[-1] != size:
            mask = F.interpolate(
                mask[None, None].float(), (size, size), mode="nearest"
            )[0, 0].bool()
        bank[i] = mask.to(device)
    return bank


class OnlineTeacher:
    """The frozen DINO prefix is shared through the session cache."""

    def __init__(self, student):
        self.net = copy.deepcopy(student).eval().requires_grad_(False)
        source = dict(student.marco.named_parameters())
        self.updates = [
            (ema, source[k])
            for k, ema in self.net.marco.named_parameters()
            if source[k].requires_grad
        ]

    @torch.no_grad()
    def step(self, momentum):
        for target, source in self.updates:
            target.lerp_(source, 1.0 - momentum)

    def state(self):
        return {
            k: v.detach().cpu().clone() for k, v in self.net.marco.state_dict().items()
        }

    def restore(self, state):
        self.net.marco.load_state_dict(state, strict=True)

    @torch.no_grad()
    def targets(self, pair, cache, masks, amp, generator=None):
        a, b, links = pair
        size = masks.size(-1)
        anchors = torch.tensor(
            links, dtype=torch.float32, device=cache.device
        ).transpose(0, 1)
        anchors = (anchors * size).clamp(1e-4, size - 1 - 1e-4)
        choice = [a, b]
        with torch.autocast(cache.device.type, enabled=amp, dtype=torch.bfloat16):
            features = self.net.marco.upscale(self.net.suffix(cache[choice]))
        _, pool = mine(features.float(), masks[choice], anchors, training=True)
        if pool is None or pool.shape[1] < 100:
            return None
        ids = torch.randperm(pool.shape[1], device=cache.device, generator=generator)[
            :300
        ]
        return pool[:, ids].float()


def dense_loss(model, names, visual, fields, pair, points, size, weights=None):
    """Keep direct visual supervision when also training the fused score."""
    i, j = names.index(pair[0]), names.index(pair[1])

    def take(k):
        return visual[k : k + 1].float(), None if fields is None else fields[k : k + 1]

    joint, raw = model.score(take(i), take(j), points[:1], size)
    h, w = joint.shape[-2:]
    objective = SoftArgmaxL2Loss(h, w, tau=model.marco.softmax_temp)
    value = objective(raw, points[1:], (size, size), visible_kps=weights)
    if fields is not None:
        value = 0.5 * (value + objective(joint, points[1:], (size, size)))
    return value / points.size(1)
