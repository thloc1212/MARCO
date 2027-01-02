"""Small CPU tests for the complete online quality-training path."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_paired import make

from tools import anchor_quality as aq
from tools import anchor_repair as repair
from tools import field_state, storage
from tools import train_fields as train
from tools.field_data import normalize
from tools.field_teacher import dense_loss
from tools.quality_comparison import comparison
from tools.quality_eval import aggregate
from tools.quality_pilot import within_pair_rejection
from tools.train_quality import REF_BEST, reference


def identity(size):
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return (
        torch.stack([x, y], -1).int(),
        x < size // 2,
        size**2,
        size**2 // 2,
        x >= size // 2,
    )


def net():
    result = make(False)
    result.quality = aq.predictor()
    return result


class QualityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.rgb = torch.randint(0, 256, (3, 3, 24, 24), dtype=torch.uint8)
        self.masks = torch.ones(3, 24, 24, dtype=torch.bool)
        self.links = [((v, v), (v, v)) for v in [0.125, 0.25, 0.375, 0.5, 0.625, 0.75]]
        self.pair = (0, 1, self.links)

    def test_no_hidden_target_used_in_mining_or_weight(self):
        model = net()
        teacher = aq.QualityTeacher(model)
        teacher.scales[0, 1] = (1, 1)
        cache = model.prefix(normalize(self.rgb))

        def gen():
            return torch.Generator().manual_seed(72)

        hidden = torch.randperm(len(self.links), generator=gen())[:2].tolist()
        changed = list(self.links)
        for i in hidden:
            changed[i] = (changed[i][0], (0.97, 0.02))

        def evaluate(p):
            return teacher.targets(
                p, cache, self.masks, False, gen(), model.quality, 1200
            )

        with patch.object(aq, "mine", return_value=("ok", identity(24))) as miner:
            a = evaluate(self.pair)
            b = evaluate((0, 1, changed))
            known = miner.call_args_list[0].args[2]
            self.assertEqual(known.shape, (2, 4, 2))
            torch.testing.assert_close(known, miner.call_args_list[1].args[2])
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(teacher.replay[:2, :-1], teacher.replay[2:, :-1])
        self.assertEqual(teacher.replay[:, -1].tolist(), [1, 1, 0, 0])
        self.assertTrue(not a[1].requires_grad)
        teacher.quality_loss(model.quality, 1).backward()
        self.assertTrue(all(p.grad is not None for p in model.quality.parameters()))
        self.assertTrue(all(p.grad is None for p in model.marco.parameters()))

    def test_distance_quota_and_ranking(self):
        for n in [100, 300, 501, 1200]:
            f = torch.rand(n, aq.FEATURES)
            logits = torch.randn(n, requires_grad=True)
            idx, w = aq.choose(f, logits, aq.WARMUP)
            k = min(n, aq.LIMIT)
            self.assertEqual(len(idx.unique()), k)
            self.assertFalse(w.requires_grad)
            torch.testing.assert_close(w.mean(), torch.tensor(1.0))
            for cut in [0.05, 0.1, 0.3, 0.5, 0.7]:
                group = f[:, 0] < cut
                self.assertLessEqual(
                    abs(int(group[idx].sum()) - int(group.sum()) * k / n), 1.0001
                )
            if n == 1200:
                best = logits.detach()[f[:, 0].argsort()].reshape(-1, 4).max(1).values
                torch.testing.assert_close(logits.detach()[idx], best)

    def test_real_miner_and_probe(self):
        maps = torch.randn(2, 16, 12, 12)
        maps[1] = torch.roll(maps[0], 1, dims=2)
        anchors = torch.tensor(
            [
                [[4.0, 4.0], [4.0, 17.0], [16.0, 4.0]],
                [[6.0, 4.0], [6.0, 17.0], [18.0, 4.0]],
            ]
        )
        status, bank = aq.mine(
            maps, self.masks[:2], anchors, training=True, candidates=True
        )
        self.assertEqual(status, "ok")
        candidates = (bank[0][..., 0] >= 0).nonzero().flip(1)
        self.assertGreater(len(candidates), 100)
        pts, f, valid = aq.evidence(
            maps, self.masks[:2], anchors, (24, 24), bank, candidates
        )
        self.assertTrue(valid.all() and torch.isfinite(f).all())
        self.assertEqual(f.shape, (len(candidates), aq.FEATURES))
        self.assertEqual(int(f[:, 4].sum()), bank[3])
        self.assertEqual(pts.shape[1], bank[2])
        self.assertEqual(aq.labels(pts, pts[1], 24).sum(), len(candidates))

    def test_no_proposal_and_single_support(self):
        model = net()
        teacher = aq.QualityTeacher(model)
        teacher.scales[0, 1] = (1, 1)
        cache = model.prefix(normalize(self.rgb))
        self.assertIsNone(teacher.quality_loss(model.quality, 1))
        for data in [("empty_mask", None), ("ok", identity(24))]:
            with patch.object(aq, "mine", return_value=data):
                ret = teacher.targets(
                    (0, 1, self.links[:1]),
                    cache,
                    self.masks,
                    False,
                    torch.Generator(),
                    model.quality,
                    1,
                )
                self.assertEqual(ret is None, data[1] is None)
                self.assertEqual(len(teacher.replay), 0)

    def test_weighted_dense_gradient(self):
        m = net()
        x = torch.randn(2, 8, 10, 10, requires_grad=True)
        pts = torch.rand(2, 4, 2) * 23

        def evaluate(p, w=None):
            return dense_loss(m, [0, 1], x, None, self.pair, p, 24, w)

        torch.testing.assert_close(evaluate(pts, torch.ones(4)), evaluate(pts))
        l = evaluate(pts, torch.tensor([4.0, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(l, evaluate(pts[:, :1]))
        l.backward()
        self.assertGreater(x.grad.norm(), 0)

    def test_equal_budget_probe(self):
        result = aggregate(
            [
                {
                    "hidden": 5,
                    "class": "test",
                    "candidates": [
                        [0.99, 1, 0, 1],
                        [0.5, 0, 1, 1],
                        [0.3, 1, 1, 0],
                        [0.1, 0, 0, 0],
                    ],
                }
            ]
        )
        self.assertEqual(result["original_filter"]["correct"], 1)
        self.assertEqual(result["same_count_per_class_and_distance"]["correct"], 2)
        self.assertEqual(result["same_count_per_class_and_distance"]["far_count"], 1)
        self.assertEqual(result["same_count_per_class"]["far_count"], 2)

    def test_comparison_clusters_reverse_directions(self):
        ids = ["000001-a-b:c", "000002-b-a:c"]
        a = {k: {"category": "c", "old": [0.05, 0.07], "new": [0.09]} for k in ids}
        b = {k: {"category": "c", "old": [0.04, 0.01], "new": [0.02]} for k in ids}
        result = comparison(a, b)
        self.assertEqual(result["new@0.05"]["paired_ci95_pp"], [-100.0, -100.0])
        self.assertEqual(result["old@0.05"]["delta_pp"], -50.0)
        self.assertEqual(result["new@0.10"]["unordered_pairs"], 1)
        with self.assertRaises(ValueError):
            comparison(a, {ids[0]: b[ids[0]]})

    def test_joint_optimizer_and_exact_resume(self):
        self.check_resume("anchor-quality-01")

    def test_repair_optimizer_and_exact_resume(self):
        self.check_resume(repair.RUN_ID)

    def check_resume(self, run_id):
        def mine(*args, **kwargs):
            bank = identity(24)
            if kwargs.get("return_accepted"):
                src = bank[1].nonzero().flip(1)
                return "ok", (bank, torch.stack((src, src)))
            return "ok", bank

        def reader(scales):
            scales[0, 1] = (1, 1)
            return [1, 2, 3], [self.pair] * 12

        def val(model, device, limit):
            return {"quality": {"PCK@0.05": 40}}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(storage, "RUN", Path(tmp)),
            patch.object(train, "EPOCHS", 2),
            patch.object(train, "TRAIN_SIZE", 24),
            patch.object(train, "BATCH", 2),
            patch.object(train, "read_train", reader),
            patch.object(train, "train_masks", return_value=self.masks),
            patch.object(
                train,
                "precache",
                side_effect=lambda m, *a: (self.rgb, m.prefix(normalize(self.rgb))),
            ),
            patch.object(aq, "mine", side_effect=mine),
            patch.object(repair, "mine", side_effect=mine),
            patch.object(aq, "WARMUP", 1),
            patch.object(train, "validate", val),
            patch.object(field_state.Backups, "submit") as upload,
        ):

            def run(n):
                folder = Path(tmp) / str(n) / "quality"
                folder.mkdir(exist_ok=True, parents=True)
                m = net()
                frozen = m.marco.dino.conv.weight.detach().clone()
                a = m.trainable_state()
                best, _ = train.fit(
                    m,
                    torch.device("cpu"),
                    {"git": "test", "bf16": False, "fit_epochs": 2, "run": run_id},
                    1,
                    folder,
                )
                self.assertEqual(best, 1)
                torch.testing.assert_close(frozen, m.marco.dino.conv.weight)
                self.assertTrue(
                    all(
                        not torch.equal(v, m.trainable_state()[k]) for k, v in a.items()
                    )
                )
                return torch.load(folder / "latest.pt", weights_only=True)

            one = run(1)
            upload.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run(2)
            upload.side_effect = None
            two = run(2)
            for k in ("current", "teacher"):
                torch.testing.assert_close(one[k], two[k], rtol=0, atol=0)
            self.assertEqual(
                one["optimizer"]["param_groups"], two["optimizer"]["param_groups"]
            )
            torch.testing.assert_close(
                one["optimizer"]["state"], two["optimizer"]["state"], rtol=0, atol=0
            )
            for k in ("weights", "ema"):
                torch.testing.assert_close(
                    one["best"][k], two["best"][k], rtol=0, atol=0
                )
            for k in ("git", "score", "epoch", "branch", "arm"):
                self.assertEqual(one["best"][k], two["best"][k])
            self.assertGreater(len(two["teacher"]["replay"]), 0)
            self.assertIn("ema", two["best"])
            self.assertEqual(len(two["history"]), 2)
            if run_id == repair.RUN_ID:
                probes = two["history"][-1]["train"]["probe"]
                self.assertGreater(probes["eligible_after_warmup"], 0)

    def test_within_pair_excludes_wrong_and_missing_proposals(self):
        one = {
            "id": "1-a-b:cat",
            "category": "cat",
            "raw": [0.01, 0.05, 0.06, None],
            "keep": [True, False, True, True],
            "distance": [0.1, 0.2, 0.3, 0.4],
        }
        reverse = dict(one, id="2-b-a:cat")
        ineligible = dict(one, id="3-c-d:cat", raw=[None, 0.02, None, None])
        both = dict(one, id="4-d-e:cat", keep=[True] * 4)
        s = within_pair_rejection([one, reverse, ineligible, both])
        self.assertEqual(s["eligible_directions"], 3)
        self.assertEqual(s["unordered_pairs"], 2)
        self.assertEqual(s["far_minus_near_pp"], 50.0)

    def test_read_control_checkpoint_for_missing_scores(self):
        from tools import train_quality as tq

        model = net()
        expected = make(False).trainable_state()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(storage, "RUN", Path(tmp)),
        ):

            def fetch(cmd, root, dest, *args):
                if cmd == "copyto":
                    torch.save(
                        {
                            "weights": expected,
                            "git": tq.REF_GIT,
                            "arm": "control",
                            "epoch": 2,
                            "score": 78.57979,
                        },
                        dest,
                    )

            with (
                patch.object(storage, "rc", side_effect=fetch),
                patch.object(storage, "digest", return_value=REF_BEST),
                patch.object(tq, "evaluate", return_value={"best_epoch": 2}) as mock,
            ):
                self.assertEqual(reference(model, "cpu", 1), {"best_epoch": 2})
                mock.assert_called_once()
                self.assertFalse(hasattr(model, "quality"))
                torch.testing.assert_close(model.trainable_state(), expected)

    def test_reuse_old_control_if_test_exists(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(storage, "RUN", Path(tmp)),
        ):

            def fetch(cmd, root, folder, *args):
                from tools.train_quality import REF_GIT

                self.assertEqual(cmd, "copy")
                path = Path(folder) / "summary.json"
                storage.write(path, {"best_epoch": 2})
                storage.write(
                    Path(folder) / "complete.json",
                    {
                        "git": REF_GIT,
                        "files": {
                            "best.pt": REF_BEST,
                            "summary.json": storage.digest(path),
                        },
                    },
                )

            with patch.object(storage, "rc", side_effect=fetch) as rc:
                for _ in range(2):
                    self.assertEqual(reference(None, None, 1)["best_epoch"], 2)
                self.assertEqual(rc.call_count, 1)
