"""Offline regression tests for the paired MARCO experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_fields import TinyDino

from models.fields import JointFields, harmonic, solve_fields
from models.marco import MARCO
from tools import field_state, storage
from tools import train_fields as t
from tools.field_data import normalize, plan
from tools.field_loss import marco_ce, train_batch
from tools.field_teacher import OnlineTeacher
from util.flow import compute_dense_flow
from util.losses import GaussianCrossEntropyLoss


def make(joint):
    torch.manual_seed(18)
    net = MARCO(TinyDino(), 8, SimpleNamespace(softmax_temp=1.0, n_upscale=1))
    return JointFields(net, use_fields=joint, grid=6, iterations=None, fields=3)


class PairedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_training_schedule(self):
        pairs = list(range(53340))
        candidates = []
        for epoch in range(1, 9):
            batches = plan(pairs, epoch, 8, 17)
            self.assertEqual(len(batches), 4445)
            self.assertEqual(batches, plan(pairs, epoch, 8, 17))
            self.assertTrue(all(len(b) == 12 and k in (1, 2) for b, k in batches))
            self.assertEqual(sorted(v for b, k in batches for v in b), pairs)
            candidates.extend(v for b, k in batches for v in b[:k])
        self.assertEqual(sorted(candidates), pairs)
        for epoch in range(1, 3):
            batches = plan(list(range(13)), epoch, 2, 17)
            self.assertEqual(sorted(v for b, k in batches for v in b), list(range(13)))

    def test_block_solver_and_gradient(self):
        a, b = [
            torch.rand(2, 3, 5, 6, dtype=torch.float64, requires_grad=True)
            for _ in range(2)
        ]
        x = torch.rand(2, 1, 5, 5, dtype=torch.float64, requires_grad=True)
        y = torch.rand(2, 1, 4, 6, dtype=torch.float64, requires_grad=True)
        ref = harmonic(a, b, x, y, 200)
        exact = solve_fields(a, b, x, y)
        torch.testing.assert_close(exact, ref, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(solve_fields(b, a, x, y), 1 - exact)
        for grad, expected in zip(
            torch.autograd.grad(exact.square().sum(), (a, b, x, y)),
            torch.autograd.grad(ref.square().sum(), (a, b, x, y)),
            strict=True,
        ):
            torch.testing.assert_close(grad, expected, atol=1e-8, rtol=1e-8)

    def test_full_grid_residual(self):
        a, b = [
            (torch.randn(4, 8, 784) * 3).softmax(-1).reshape(4, 8, 28, 28) * 156.8
            for _ in range(2)
        ]
        x = torch.rand(4, 1, 28, 27) + 0.05
        y = torch.rand(4, 1, 27, 28) + 0.05
        p = solve_fields(a, b, x, y)
        residual = (a + b) * p - b
        h = (p[:, :, :, 1:] - p[:, :, :, :-1]) * x
        v = (p[:, :, 1:] - p[:, :, :-1]) * y
        residual[:, :, :, 1:] += h
        residual[:, :, :, :-1] -= h
        residual[:, :, 1:] += v
        residual[:, :, :-1] -= v
        self.assertLess(float(residual.abs().max()), 5e-5)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_sparse_matches_upstream_value_and_gradient(self):
        # Fractional targets, different numbers of points, image borders.
        logits = torch.randn(3, 5, 21, 21, requires_grad=True)
        xy = torch.rand(3, 5, 2) * 629
        xy[0, 0] = torch.tensor([0.0001, 628.9999])
        visible = torch.rand(3, 5) > 0.2
        visible[0, 0] = True
        for sigma in (1.0, 2.25, 3.5):
            cfg = SimpleNamespace(
                loss_kernel_size=15, loss_kernel_std=sigma, schedule_std="constant"
            )
            ref = GaussianCrossEntropyLoss(cfg, softmax_temp=10.0)
            expected = ref(logits, xy, (630, 630), visible_kps=visible) / visible.sum()
            actual = marco_ce(logits.flatten(2) / 10, xy / 630, visible, sigma, 630)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits)[0],
                torch.autograd.grad(expected, logits)[0],
                rtol=1e-4,
                atol=1e-8,
            )

    def test_affine_flow_matches_original(self):
        features = torch.randn(2, 16, 14, 14)
        masks = torch.ones(2, 14, 14, dtype=torch.bool)
        pts = torch.rand(2, 5, 2) * 13
        ref = compute_dense_flow(features, masks, pts)
        fast = compute_dense_flow(features, masks, pts, batched_affine=True)
        torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)

    def test_optimizer_guard(self):
        model = make(True)
        model.marco.dino.blocks[1].adapter.down_proj.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "Frozen"):
            t.make_optimizer(model)

    def test_both_arms(self):
        models = [make(True).train(), make(False).train()]
        self.assertEqual(t.fingerprint(models[0]), t.fingerprint(models[1]))
        im = torch.randint(0, 256, (3, 3, 24, 24), dtype=torch.uint8)
        data = [
            (i, (i + 1) % 3, [((0.2, 0.3), (0.4, 0.8)), ((0.1, 0.7), (0.3, 0.2))])
            for i in range(3)
        ]
        matches = torch.rand(2, 5, 2) * 23
        first = []
        for model in models:
            self.assertTrue(model.marco.dino.blocks[1].adapter.training)
            self.assertFalse(model.marco.dino.training)
            cache = model.prefix(normalize(im))
            original = model.trainable_state()
            frozen = model.marco.dino.conv.weight.detach().clone()
            opt = t.make_optimizer(model)
            for j in range(5):
                opt.zero_grad(set_to_none=True)
                loss, stats = train_batch(
                    model, data, im, cache, False, 1.5, mined=[(data[0], matches)]
                )
                if j == 0:
                    first.append(stats[1])
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertEqual(p.grad is not None, p.requires_grad, name)
                opt.step()
            t.verify_changes(model, original, 5)
            torch.testing.assert_close(frozen, model.marco.dino.conv.weight)
            self.assertEqual(model.fields is None, model is models[1])
        torch.testing.assert_close(first[0], first[1])

    def test_resume_after_epoch(self):
        links = [
            (0, 1, [((0.1, 0.2), (0.55, 0.3))]),
            (1, 0, [((0.55, 0.3), (0.1, 0.2))]),
        ]
        keys = [("cat", "a"), ("cat", "b")]
        rgb = torch.randint(0, 256, (2, 3, 24, 24), dtype=torch.uint8)
        points = torch.rand(2, 8, 2) * 23
        val = {"joint": {"PCK@0.05": 60.0}}
        with (
            TemporaryDirectory() as tmp,
            patch.object(storage, "RUN", Path(tmp)),
            patch.object(t, "EPOCHS", 2),
            patch.object(t, "read_train", return_value=(keys, links)),
            patch.object(t, "train_masks", return_value=None),
            patch.object(
                t,
                "precache",
                side_effect=lambda m, *args: (rgb, m.prefix(normalize(rgb))),
            ),
            patch.object(OnlineTeacher, "targets", return_value=points),
            patch.object(t, "validate", return_value=val),
            patch.object(field_state.Backups, "submit") as upload,
        ):
            cfg = {"git": "test", "bf16": False}

            def run(i):
                folder = Path(tmp) / str(i) / "joint"
                folder.mkdir(parents=True, exist_ok=True)
                return t.fit(make(True), torch.device("cpu"), cfg, 1, folder)

            run(1)
            upload.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run(2)
            upload.side_effect = None
            self.assertEqual(run(2), (1, 60.0))
            one, two = [
                torch.load(Path(tmp) / str(i) / "joint/latest.pt", weights_only=True)
                for i in (1, 2)
            ]
            for key in ["current", "teacher"]:
                torch.testing.assert_close(one[key], two[key], atol=0, rtol=0)
            self.assertEqual(
                one["optimizer"]["param_groups"], two["optimizer"]["param_groups"]
            )
            torch.testing.assert_close(
                one["optimizer"]["state"], two["optimizer"]["state"], atol=0, rtol=0
            )
            torch.testing.assert_close(
                one["best"]["weights"], two["best"]["weights"], atol=0, rtol=0
            )
            self.assertEqual(one["best"]["epoch"], two["best"]["epoch"])
            with self.assertRaisesRegex(ValueError, "different commit"):
                field_state.resume(Path(tmp) / "1/joint", None, None, None, "incorrect")
