"""Continuous positions from learned boundary conditions on a patch graph."""

from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import AdaptedBlock
from .marco import MARCO


def solve_fields(a, b, horizontal, vertical):
    """Solve (L + diag(a+b))p = b by block elimination, in float32.

    Row i has the form p_i = shift_i + gain_i @ p_{i+1} after eliminating
    previous rows. Only W x W systems are needed. No dense (HW)^2 matrix.
    Positive conductances and nonzero pole mass make the system SPD.
    """
    diagonal = (
        a
        + b
        + F.pad(horizontal, (1, 0))
        + F.pad(horizontal, (0, 1))
        + F.pad(vertical, (0, 0, 1, 0))
        + F.pad(vertical, (0, 0, 0, 1))
    )
    rows = (
        torch.diag_embed(diagonal)
        - torch.diag_embed(horizontal, offset=1)
        - torch.diag_embed(horizontal, offset=-1)
    )
    links = torch.diag_embed(F.pad(vertical, (0, 0, 0, 1))).expand_as(rows)
    rhs = torch.cat((b.unsqueeze(-1), links), -1)
    saved = []
    for i in range(a.shape[-2]):
        system, target = rows[:, :, i], rhs[:, :, i]
        if i:
            prior = vertical[:, :, i - 1, :, None] * saved[-1]
            system = system - prior[..., 1:]
            target = target + F.pad(prior[..., :1], (0, a.shape[-1]))
        saved.append(torch.linalg.solve_ex(system, target).result)
    values = [saved[-1][..., :1]]
    for row in reversed(saved[:-1]):
        values.append(row[..., :1] + row[..., 1:] @ values[-1])
    return torch.stack(values[::-1], dim=2).squeeze(-1)


def harmonic(a, b, horizontal, vertical, steps):
    """Unrolled Jacobi on (L + diag(a+b)) p = b. Edges are undirected.

    No wraparound at image boundaries. Each update is a convex combination of
    the neighbours and the two boundary values 0 and 1, in float32.
    """
    left = F.pad(horizontal, (1, 0, 0, 0))
    right = F.pad(horizontal, (0, 1, 0, 0))
    top = F.pad(vertical, (0, 0, 1, 0))
    bottom = F.pad(vertical, (0, 0, 0, 1))
    inv = (a + b + left + right + top + bottom).clamp_min(1e-8).reciprocal()
    p = torch.full_like(b, 0.5)
    for _ in range(steps):
        z = F.pad(p, (1, 1, 1, 1))
        p = (
            b
            + left * z[:, :, 1:-1, :-2]
            + right * z[:, :, 1:-1, 2:]
            + top * z[:, :, :-2, 1:-1]
            + bottom * z[:, :, 2:, 1:-1]
        ) * inv
    return p


class PositionFields(nn.Module):
    def __init__(self, channels=1024, fields=8, grid=28, iterations=32):
        super().__init__()
        self.grid, self.iterations = grid, iterations
        self.project = nn.Sequential(
            nn.Conv2d(channels, 128, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 96, 3, padding=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        # Spatial softmax cancels a channel-wise bias. Keep it for legacy states only.
        self.poles = nn.Conv2d(96, 2 * fields, 1, bias=iterations is not None)
        self.edges = nn.Conv2d(96, 24, 1)

    def forward(self, tokens):
        z = self.project(
            F.interpolate(
                tokens.float(),
                (self.grid, self.grid),
                mode="bilinear",
                align_corners=False,
            )
        )
        logits, embed = self.poles(z), self.edges(z)
        with torch.autocast(tokens.device.type, enabled=False):
            # Each pole distributes a fixed amount of boundary mass across patches.
            logits = logits.float()
            mass = (logits.flatten(2) * 3.0).softmax(-1).reshape_as(logits)
            a, b = (mass * (0.20 * self.grid**2)).chunk(2, dim=1)
            emb = F.normalize(embed.float(), dim=1)

            def weight(diff):
                return 0.05 + torch.exp(-diff.square().sum(1, keepdim=True))

            wx = weight(emb[:, :, :, 1:] - emb[:, :, :, :-1])
            wy = weight(emb[:, :, 1:] - emb[:, :, :-1])
            if self.iterations is None:
                return solve_fields(a, b, wx, wy)
            return harmonic(a, b, wx, wy, self.iterations)


def penalty(src, dst):
    """Pairwise mean squared difference [B,Q,K] vs [B,K,H,W]."""
    flat = dst.float().flatten(2)
    src = src.float()
    with torch.autocast(src.device.type, enabled=False):
        return (
            src.square().sum(-1, keepdim=True)
            + flat.square().sum(1, keepdim=True)
            - 2 * torch.bmm(src, flat)
        ).clamp_min(0) / src.size(-1)


def diversity(p):
    z = p.flatten(2)
    z = z - z.mean(2, keepdim=True)
    std = (z.square().mean(2) + 1e-6).sqrt()
    norm = F.normalize(z, dim=-1)
    corr = norm @ norm.transpose(1, 2)
    eye = torch.eye(corr.size(-1), device=z.device)
    return (F.relu(0.14 - std) / 0.14).square().mean() + (
        (1 - eye) * corr.square()
    ).mean(), std.mean()


class JointFields(nn.Module):
    """Frozen DINO prefix, trainable AdaptFormer, MARCO upsampler and field branch."""

    def __init__(self, marco, *, use_fields=True, **kwargs):
        super().__init__()
        self.marco = marco.requires_grad_(False)
        self.marco.upscale.requires_grad_(True)
        blocks = marco.dino.blocks
        self.cut = next(i for i, b in enumerate(blocks) if isinstance(b, AdaptedBlock))
        for b in blocks:
            if isinstance(b, AdaptedBlock):
                b.adapter.requires_grad_(True)
        self.fields = PositionFields(marco.embed_dim, **kwargs) if use_fields else None
        self.strength = nn.Parameter(torch.tensor(-1.2)) if use_fields else None

    def train(self, mode=True):
        super().train(mode)
        self.marco.dino.eval()
        for block in self.marco.dino.blocks:
            if isinstance(block, AdaptedBlock):
                block.adapter.train(mode)
        return self

    @property
    def beta(self):
        # Preserve MARCO's original dot-product / temperature convention.
        return self.strength.sigmoid() * self.marco.embed_dim

    @torch.no_grad()
    def prefix(self, images):
        d = self.marco.dino
        x = d.prepare_tokens_with_masks(images)
        for i in range(self.cut):
            x = d.blocks[i](x)
        return x

    def suffix(self, x):
        d = self.marco.dino
        for i in range(self.cut, len(d.blocks)):
            x = d.blocks[i](x)
        x = d.norm(x)[:, 1 + d.num_register_tokens :]
        n = isqrt(x.shape[1])
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), n, n).contiguous()

    def encode(self, images):
        z = self.suffix(self.prefix(images))
        return self.marco.upscale(z), self.fields(
            z
        ) if self.fields is not None else None

    def score(self, src, dst, query, size):
        """Queries are independent. No target landmarks, boxes or masks enter."""
        x, p = src
        y, r = dst
        shape = y.shape[-2:]
        feat = MARCO.sample_descriptors(x, query, (size, size))
        sim = feat @ y.flatten(2)
        if self.fields is None:
            raw = sim.float().reshape(*sim.shape[:2], *shape)
            return raw, raw
        # Match training's interpolation convention on both sides of the pair.
        high = F.interpolate(p, shape, mode="bilinear", align_corners=False)
        pos = MARCO.sample_descriptors(high, query, (size, size))
        delta = penalty(
            pos, F.interpolate(r, shape, mode="bilinear", align_corners=False)
        )
        shape = (*sim.shape[:2], *shape)
        return (sim.float() - self.beta * delta).reshape(shape), sim.float().reshape(
            shape
        )

    def forward(self, images, query):
        _, n, _, h, w = images.shape
        if n != 2 or h != w:
            raise ValueError("Expected square source-target pairs")
        x, p = self.encode(images.flatten(0, 1))
        scores, _ = self.score(
            (x[::2], None if p is None else p[::2]),
            (x[1::2], None if p is None else p[1::2]),
            query,
            h,
        )
        return self.marco.predict_from_logits(scores, (h, w))

    def trainable_state(self):
        # The upstream MARCO.state_dict deliberately omits the frozen backbone.
        return {
            k: p.detach().cpu().clone()
            for k, p in self.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def restore_trainable(self, state):
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if params.keys() != state.keys():
            raise ValueError("Trainable parameter names do not match")
        for k, p in params.items():
            if p.shape != state[k].shape:
                raise ValueError(k)
            p.copy_(state[k])
