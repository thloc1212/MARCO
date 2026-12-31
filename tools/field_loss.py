"""One joint optimization step. The graph is always inferred from images."""

import torch
from torch.nn import functional as F

from models.fields import diversity, penalty

from .field_data import normalize, pack, sample
from .field_teacher import dense_loss


def gaussian_ce(scores, xy, valid, sigma):
    """Gaussian-smoothed likelihood of the target, with no mass on padded queries."""
    n = round(scores.size(-1) ** 0.5)
    axis = torch.arange(n, device=xy.device)
    delta = axis - xy.unsqueeze(-1) * (n - 1)
    kernel = (-0.5 * (delta / sigma).square()).softmax(-1)
    label = kernel[:, :, 1, :, None] * kernel[:, :, 0, None, :]
    ce = -(scores.float().log_softmax(-1) * label.flatten(2)).sum(2)
    return (ce * valid).sum() / valid.sum().clamp_min(1)


def interventions(images, n):
    """A texture/colour intervention and a separate geometric transformation.

    Grid maps output points to the original view for both image and field sampling.
    """
    dev = images.device

    def rnd(*shape):
        return torch.rand(*shape, device=dev)

    rgb = images[:1]
    gray = rgb.mean(1, keepdim=True)
    changed = (gray + (rgb - gray) * rnd(1, 1, 1, 1)) * (
        0.6 + 0.8 * rnd(1, 3, 1, 1)
    ) + (rnd(1, 3, 1, 1) - 0.5) * 0.8
    # Change local appearance without moving the reference coordinates.
    mask = F.interpolate(
        (rnd(1, 1, 6, 6) < 0.14).float(), rgb.shape[-2:], mode="nearest"
    )
    changed = changed * (1 - mask) + 0.25 * mask * torch.randn_like(changed)
    angle = (rnd(1) - 0.5) * 0.60
    co, si = angle.cos(), angle.sin()
    sx, sy = 0.80 + 0.35 * rnd(2)
    tx, ty = (rnd(2) - 0.5) * 0.30
    theta = torch.cat(
        [co * sx, -si * sy, tx[None], si * sx, co * sy, ty[None]]
    ).reshape(1, 2, 3)

    def grid(size):
        return F.affine_grid(theta, (1, 1, size, size), align_corners=False)

    warped = F.grid_sample(
        images[1:2], grid(images.size(-1)), align_corners=False, padding_mode="border"
    )
    return torch.cat((changed, warped)), grid(n)


def train_batch(model, batch, rgb, cache, amp, sigma, *, mined=None):
    device = cache.device
    names, source, idx, xy, valid = pack(batch, device)
    count = len(names)
    ids = torch.tensor(names, device=device)
    pick = torch.randperm(count, device=device)[:2]
    n = model.fields.grid
    views, warp = interventions(normalize(rgb[ids[pick]]), n)
    with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
        extra = model.prefix(views)
        x = model.suffix(torch.cat((cache[ids], extra.to(cache.dtype))))
        visual = model.marco.upscale(x[:count])
        pos = model.fields(x)
    p = pos[:count]
    high = F.interpolate(p, visual.shape[-2:], mode="bilinear", align_corners=False)
    s = sample(visual, source, idx)
    # Do not quantize the small field differences or the softmax.
    with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
        visual_scores = torch.bmm(s, visual.flatten(2))
    src_position = sample(high, source, idx)
    scores = visual_scores.float() - model.beta * penalty(src_position, high)
    joint = gaussian_ce(scores / model.marco.softmax_temp, xy, valid, sigma)
    local = -penalty(src_position, p) / 0.012
    # A field node i represents the centre (i+0.5)/n at the full resolution.
    field = gaussian_ce(local, (xy * n - 0.5) / (n - 1), valid, 1.0)
    original = p[pick]
    appearance = (pos[-2] - original[0]).square().mean()
    target = F.grid_sample(
        original[1:2], warp, align_corners=False, padding_mode="border"
    )
    overlap = warp.abs().amax(-1) < 1 - 1 / n
    geometry = (
        (pos[-1:] - target).square().mean(1) * overlap
    ).sum() / overlap.sum().clamp_min(1)
    spread, std = diversity(pos)
    dense = joint.new_zeros(())
    num_dense = 0
    if mined is not None and mined[1] is not None:
        pair, points = mined
        num_dense = points.size(1)
        dense = dense_loss(model, names, visual, p, pair, points, rgb.shape[-1])
    loss = joint + dense + 0.25 * field + 4 * (appearance + geometry) + 0.4 * spread
    values = torch.stack(
        (
            loss,
            joint,
            dense,
            joint.new_tensor(float(num_dense)),
            field,
            appearance,
            geometry,
            spread,
            std,
            model.beta,
        )
    ).detach()
    return loss, values


LOG_KEYS = (
    "loss",
    "joint_ce",
    "dense_l2",
    "dense_points",
    "field_ce",
    "appearance",
    "geometry",
    "diversity",
    "field_std",
    "beta",
)
