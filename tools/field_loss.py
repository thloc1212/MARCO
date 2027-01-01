"""One joint optimization step. The graph is always inferred from images."""

import torch
from torch.nn import functional as F

from models.fields import diversity, penalty
from util.geometry import (
    create_batch_kernel_grid,
    gaussian_kernel_generator,
    normalize_coordinates,
)

from .field_data import normalize, pack, sample
from .field_teacher import dense_loss


def marco_ce(scores, xy, valid, sigma, size):
    """Vectorized upstream GaussianCrossEntropyLoss, averaged over real points.

    The target is in fractions of image size. The decoder uses align-corners.
    Sample probabilities at fractional positions before taking log, as upstream.
    """
    n = round(scores.size(-1) ** 0.5)
    centers = xy[valid] * size / (size - 1) * (n - 1)
    grid = (
        centers[:, None, None, :] + create_batch_kernel_grid(1, 1, 15, xy.device)[0, 0]
    )
    inside = ((grid > 0) & (grid < n - 1)).all(-1)
    prob = scores[valid].float().softmax(-1).reshape(-1, 1, n, n)
    samples = F.grid_sample(
        prob + 1e-6,
        normalize_coordinates(grid, (n, n)),
        align_corners=True,
        padding_mode="border",
    )[:, 0]
    kernel = gaussian_kernel_generator(15, sigma, xy.device)
    return -(inside * kernel * samples.log()).sum((1, 2)).mean()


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


def train_batch(model, batch, rgb, cache, amp, sigma, *, mined=()):
    device, size = cache.device, rgb.shape[-1]
    names, source, idx, xy, valid = pack(batch, device, size)
    count = len(names)
    ids = torch.tensor(names, device=device)
    use_fields = model.fields is not None
    with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
        tokens = cache[ids]
        if use_fields:
            pick = torch.randperm(count, device=device)[:2]
            n = model.fields.grid
            with torch.autocast(device.type, enabled=False):
                views, warp = interventions(normalize(rgb[ids[pick]]), n)
            tokens = torch.cat((tokens, model.prefix(views).to(cache.dtype)))
        x = model.suffix(tokens)
        visual = model.marco.upscale(x[:count])
        pos = model.fields(x) if use_fields else None

    # Keep the dot products and sparse subpixel supervision in float32.
    visual = visual.float()
    raw = torch.bmm(sample(visual, source, idx), visual.flatten(2))
    temp = model.marco.softmax_temp
    direct = marco_ce(raw / temp, xy, valid, sigma, size)
    zero = direct.new_zeros(())
    p = None
    sparse = direct
    field = appearance = geometry = spread = std = beta = zero
    joint = direct
    if use_fields:
        p = pos[:count]
        high = F.interpolate(p, visual.shape[-2:], mode="bilinear", align_corners=False)
        src_position = sample(high, source, idx)
        beta = model.beta
        scores = raw - beta * penalty(src_position, high)
        joint = marco_ce(scores / temp, xy, valid, sigma, size)
        sparse = 0.5 * (direct + joint)
        local = -penalty(src_position, p) / 0.012
        # Map the CE target to the same grid used by interpolate(align_corners=False).
        side = visual.shape[-1]
        coord = xy * size / (size - 1) * (side - 1)
        field_xy = ((coord + 0.5) * (n / side) - 0.5) / (n - 1)
        field = gaussian_ce(local, field_xy, valid, 1.0)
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

    num_dense = sum(entry[1].size(1) for entry in mined)
    dense = zero
    for pair, points, *weights in mined:
        dense = dense + dense_loss(
            model, names, visual, p, pair, points, size, *weights
        ) * (points.size(1) / num_dense)
    loss = sparse + dense + 0.25 * field + 4 * (appearance + geometry) + 0.4 * spread
    values = torch.stack(
        (
            loss,
            direct,
            joint,
            dense,
            zero.new_tensor(float(num_dense)),
            field,
            appearance,
            geometry,
            spread,
            std,
            beta,
        )
    ).detach()
    return loss, values


LOG_KEYS = (
    "loss",
    "visual_ce",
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
