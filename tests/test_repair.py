"""Training-only exchange, masked probes, reference checks and completed-run guards."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_quality import identity, net

from tools import anchor_repair as repair
from tools import storage
from tools.field_data import normalize
from tools.field_teacher import OnlineTeacher
from tools.quality_eval import exchange_probe
from tools.repair_report import load_archive


class RepairTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.masks = torch.ones(2, 24, 24, dtype=torch.bool)

    def test_conservation_and_warmup(self):
        logits = torch.tensor([-3, -1, 0, -2, 3, 4, 0, 9, -3.0])
        far = torch.tensor([0, 0, 0, 1, 1, 0, 1, 1, 0], dtype=torch.bool)
        self.assertEqual(repair.exchange(logits, far, 5, 1000).tolist(), list(range(5)))
        ids = repair.exchange(logits, far, 5, 1001)
        self.assertEqual(ids.tolist(), [5, 1, 2, 6, 4])
        for n, m in [(100, 0), (105, 23), (222, 957), (300, 900)]:
            logits = torch.randn(n + m)
            far = torch.rand(n + m) > 0.24
            ids = repair.exchange(logits, far, n, 2000)
            changed = ids >= n
            self.assertEqual(len(ids.unique()), n)
            self.assertTrue(torch.equal(far[ids], far[:n]))
            self.assertTrue((logits[ids[changed]] >= 0).all())
            self.assertTrue((logits[:n][changed] < 0).all())

    def test_real_full_bank_matches_original_pool(self):
        maps = torch.randn(2, 16, 12, 12)
        maps[1] = torch.roll(maps[0], 1, dims=2)
        links = torch.tensor(
            [
                [[4.0, 4.0], [4.0, 17.0], [16.0, 4.0]],
                [[6.0, 4.0], [6.0, 17.0], [18.0, 4.0]],
            ]
        )
        _, pool = repair.mine(maps, self.masks, links, training=True)
        matches = repair.image_matches(maps, repair.feature_masks(maps, self.masks))
        _, (bank, accepted) = repair.mine(
            maps,
            self.masks,
            links,
            training=True,
            return_accepted=True,
            matches=matches,
        )
        self.assertGreater(pool.shape[1], 100)
        self.assertTrue(torch.equal(pool, accepted))
        x, y = pool[0].long().T
        self.assertTrue(bank[1][y, x].all())
        self.assertTrue(torch.equal(bank[0][y, x], pool[1]))
        # A prior full-GT interpolation must leave the shared visual matches
        # intact, even if those same keypoints are hidden in a second pass.
        _, hidden = repair.mine(
            maps,
            self.masks,
            links[:, :2],
            training=True,
            candidates=True,
            matches=matches,
        )
        _, independent = repair.mine(
            maps, self.masks, links[:, :2], training=True, candidates=True
        )
        self.assertIsNotNone(hidden)
        torch.testing.assert_close(hidden, independent, rtol=0, atol=0)

    def test_missing_masks_skip_pair(self):
        model = net()
        teacher = repair.RepairTeacher(model)
        teacher.scales[0, 1] = (1, 1)
        cache = model.prefix(
            normalize(torch.randint(0, 256, (2, 3, 24, 24), dtype=torch.uint8))
        )
        pair = (0, 1, [((v, v), (v, v)) for v in [0.1, 0.5]])
        out = teacher.targets(
            pair, cache, ~self.masks, False, torch.Generator(), model.quality, 1200
        )
        self.assertIsNone(out)
        self.assertEqual(teacher.metrics()["hidden"], 1)
        self.assertEqual(len(teacher.replay), 0)

    def test_control_identity_and_no_leakage_in_head_inputs(self):
        model = net()
        teacher = repair.RepairTeacher(model)
        teacher.scales[0, 1] = (1, 1)
        control = OnlineTeacher(model)
        cache = model.prefix(
            normalize(torch.randint(0, 256, (2, 3, 24, 24), dtype=torch.uint8))
        )
        links = [((v, v), (v, v)) for v in [0.125, 0.25, 0.375, 0.5, 0.625, 0.75]]
        bank = identity(24)
        xy = bank[1].nonzero().flip(1)
        accepted = torch.stack((xy, xy))
        call_sizes = []

        def mine(maps, masks, anchors, **kwargs):
            call_sizes.append(anchors.size(1))
            return "ok", (bank, accepted) if kwargs.get("return_accepted") else bank

        def rng():
            return torch.Generator().manual_seed(17)

        pair = (0, 1, links)
        with patch("tools.field_teacher.mine", return_value=("ok", accepted)):
            expected = control.targets(pair, cache, self.masks, False, rng())
        with patch.object(repair, "mine", side_effect=mine):
            pts, w = teacher.targets(
                pair, cache, self.masks, False, rng(), model.quality, 1
            )
            torch.testing.assert_close(pts, expected)
            self.assertIsNone(w)
            hidden = torch.randperm(
                6, generator=torch.Generator().manual_seed(10000017)
            )[:2]
            altered = list(links)
            for i in hidden:
                altered[i] = (links[i][0], (0.01, 0.99))

            # A deterministic head votes against every accepted point.
            def vote(x):
                return 1 - 2 * x[:, 4:5]

            result, w = teacher.targets(
                (0, 1, altered), cache, self.masks, False, rng(), vote, 1001
            )
            self.assertEqual(call_sizes, [6, 4, 6, 4])
            self.assertIsNone(w)
            self.assertEqual(pts.shape, result.shape)
            self.assertGreater(teacher.metrics()["from_rejected"], 0)
            self.assertEqual(teacher.metrics()["changed_pairs"], 1)
            torch.testing.assert_close(teacher.replay[:2, :-1], teacher.replay[2:, :-1])
            self.assertEqual(teacher.replay[:, -1].tolist(), [1, 1, 0, 0])

    def test_sparse_probe_expected_value_and_isolation(self):
        audit = exchange_probe(
            [
                {
                    "candidates": [
                        [0.1, 0, 1, 1],
                        [0.1, 1, 1, 1],
                        [0.9, 1, 0, 1],
                        [0.8, 1, 0, 0],
                    ]
                },
                {"candidates": [[0.2, 0, 1, 0]]},
            ]
        )
        self.assertEqual(audit["exchanges"], 1)
        self.assertEqual(audit["expected_lost"], 0.5)
        self.assertEqual(audit["expected_precision_pct"], 50.0)

    def test_no_checkpoint_fallback_on_changed_archive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "rc") as rc:
            folder = Path(tmp)
            (folder / "DONE.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                load_archive(folder, "prev", "DONE.json", "bad", {"x": "reference"})
            self.assertEqual(rc.call_count, 1)

    def test_verified_done_and_corruption(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(storage, "RUN", Path(tmp)),
            patch.object(storage, "git_sha", return_value="pinned"),
            patch.object(storage, "upload") as upload,
        ):
            storage.write(storage.RUN / "config.json", {"git": "pinned"})
            storage.write(storage.RUN / "summary.json", {"ok": True})
            storage.snapshot(final=True)
            upload.reset_mock()
            storage.check_run()
            upload.assert_called_once()
            storage.write(storage.RUN / "summary.json", {})
            with self.assertRaisesRegex(RuntimeError, "Bad completed run"):
                storage.check_run()
