"""CPU regression tests for field training. No pretrained weights or network needed."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from models.adapters import AdaptedBlock
from models.fields import JointFields, harmonic, penalty
from models.marco import MARCO
from tools import experiment
from tools.field_data import normalize, pack, sample, tiles
from tools.field_loss import train_batch
from tools.field_teacher import OnlineTeacher, dense_loss
from tools.train_fields import report


class TinyDino(nn.Module):
    num_register_tokens = 0
    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(8)
        block = nn.Module()
        for name in ["ls1", "norm1", "attn", "ls2", "norm2", "mlp"]:
            setattr(block, name, nn.Identity())
        self.blocks = nn.ModuleList([nn.Identity(), AdaptedBlock(block, 8, 4)])

    def prepare_tokens_with_masks(self, images):
        tokens = self.conv(images).flatten(2).transpose(1, 2)
        return torch.cat([tokens[:, :1], tokens], dim=1)


def tiny():
    base = MARCO(TinyDino(), 8, SimpleNamespace(softmax_temp=1, n_upscale=1))
    return JointFields(base, grid=6, iterations=4, fields=3)


class FieldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.data = [
            (1, 2, [((0.4, 0.3), (0.75, 0.25)), ((0.25, 0.1), (0.1, 0.25))]),
            (2, 1, [((0.6, 0.4), (0.3, 0.2))]),
            (0, 1, [((0.7, 0.1), (0.5, 0.6))]),
        ]

    def test_no_task_checkpoint(self):
        config = SimpleNamespace(
            adaptformer_stages=(0, 1), channel_factor=0.5, n_upscale=1, softmax_temp=10
        )
        with (
            patch.object(experiment, "backbone", return_value=TinyDino()),
            patch.object(experiment.OmegaConf, "load", return_value=config),
            patch.object(
                torch, "load", side_effect=AssertionError("SPair checkpoint read")
            ),
        ):
            base = experiment.fresh_marco("cpu")
            self.assertIsInstance(base.dino.blocks[0], AdaptedBlock)
            self.assertEqual(
                base.dino.blocks[0].adapter.up_proj.weight.count_nonzero(), 0
            )

    def test_teacher_and_joint_gradient(self):
        model = tiny().train()
        teacher = OnlineTeacher(model)
        before = teacher.state()
        with torch.no_grad():
            model.marco.upscale[0].conv1.weight.add_(1.0)
        teacher.step(0.75)
        name = "upscale.0.conv1.weight"
        torch.testing.assert_close(teacher.state()[name], before[name] + 0.25)
        teacher.restore(before)
        torch.testing.assert_close(teacher.state()[name], before[name])
        self.assertFalse(any(p.requires_grad for p in teacher.net.parameters()))
        x, p = model.encode(torch.randn(3, 3, 24, 24))
        targets = torch.rand(2, 6, 2) * 23
        objective = dense_loss(model, [0, 1, 2], x, p, self.data[0], targets, 24)
        objective.backward()
        for weight in (
            model.marco.upscale[0].conv1.weight,
            model.fields.poles.weight,
            model.strength,
            model.marco.dino.blocks[1].adapter.up_proj.weight,
        ):
            self.assertGreater(weight.grad.norm().item(), 0)

    def test_solver(self):
        a = torch.zeros(1, 1, 1, 7)
        a[0, 0, 0, 0] = 1
        b = a.flip(-1)
        horizontal = torch.ones(1, 1, 1, 6, requires_grad=True)
        vertical = torch.empty(1, 1, 0, 7)
        p = harmonic(a, b, horizontal, vertical, 100)
        torch.testing.assert_close(
            p.flatten(), torch.arange(1, 8) / 8, atol=1e-5, rtol=1e-5
        )
        p[0, 0, 0, 2].backward()
        self.assertGreater(horizontal.grad.abs().sum().item(), 0)
        torch.testing.assert_close(1 - p, harmonic(b, a, horizontal, vertical, 100))

    def test_pack(self):
        keys = [("cat", "x"), ("cat", "y"), ("cat", "z")]
        groups = tiles(keys, self.data, 1, 7)
        self.assertCountEqual([x for group in groups for x in group], self.data)
        names, src, index, target, valid = pack(self.data, "cpu")
        self.assertEqual(names, [0, 1, 2])
        self.assertEqual(valid.sum().item(), 4)
        x = torch.randn(3, 4, 5, 5)
        result = sample(x, src, index)
        slots = [0, 0, 0]
        for a, b, links in self.data:
            for u, v in links:
                i = slots[b]
                expected = MARCO.sample_descriptors(
                    x[a : a + 1], torch.tensor([[u]]) * 140, (140, 140)
                )
                torch.testing.assert_close(result[b, i], expected[0, 0])
                torch.testing.assert_close(target[b, i], torch.tensor(v))
                slots[b] += 1

    def test_training_and_checkpoint(self):
        model = tiny().train()
        im = torch.randint(0, 256, (3, 3, 24, 24), dtype=torch.uint8)
        cache = model.prefix(normalize(im))
        loss, stats = train_batch(model, self.data, im, cache, False, 1.1)
        self.assertTrue(torch.isfinite(stats).all())
        loss.backward()
        for p in [
            model.strength,
            model.fields.poles.weight,
            model.fields.edges.weight,
            model.marco.upscale[0].conv1.weight,
            model.marco.dino.blocks[1].adapter.up_proj.weight,
        ]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        self.assertIsNone(model.marco.dino.conv.weight.grad)
        state = model.trainable_state()
        self.assertTrue(all("conv.weight" not in name for name in state))
        self.assertIn("strength", state)
        model.strength.detach().zero_()
        model.restore_trainable(state)
        torch.testing.assert_close(model.strength, state["strength"])
        with self.assertRaises(ValueError):
            model.restore_trainable({})

    def test_matching(self):
        net = tiny().eval()
        x, p = net.encode(torch.randn(2, 3, 24, 24))
        q = torch.tensor([[[3.0, 12.0], [20.0, 18.0]]])

        def score(query):
            return net.score((x[:1], p[:1]), (x[1:], p[1:]), query, 24)

        joint, direct = score(q)
        ref = MARCO.sample_descriptors_w_sim(x[None], q, (24, 24))
        torch.testing.assert_close(direct, ref)
        torch.testing.assert_close(
            joint[:, :1], score(q[:, :1])[0], rtol=1e-5, atol=1e-5
        )
        self.assertTrue((joint <= direct).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        desc = torch.rand(1, 5, 3)
        pts = torch.rand(1, 3, 4, 6)
        d = penalty(desc, pts)
        expected = (desc.unsqueeze(-1) - pts.flatten(2).unsqueeze(1)).square().mean(2)
        torch.testing.assert_close(d, expected)

    def test_same_checkpoint_report(self):
        data = [
            dict(
                id=str(i),
                category=c,
                view=0,
                scale_change=0,
                truncation=0,
                occlusion=0,
                old=[0.02],
                new=[v],
                distance=[0.21],
                old_visual=[0.06],
                new_visual=[0.03],
            )
            for i, (c, v) in enumerate([("tvmonitor", 0.02), ("horse", 0.25)])
        ]
        _, full = report(data, False)
        _, off = report(data, True)
        self.assertEqual(full["unseen"]["PCK@0.05"], 50.0)
        self.assertEqual(full["unseen_no_tv"]["PCK@0.05"], 0.0)
        self.assertEqual(off["unseen_no_tv"]["PCK@0.05"], 100.0)


if __name__ == "__main__":
    unittest.main()
