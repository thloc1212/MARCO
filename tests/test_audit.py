"""No internet, no live cloud account, no production files, no GPU required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import unittest
from unittest.mock import patch
import torch
from tools import storage as st, run_audit as runner, metrics, experiment, mining


class Audit(unittest.TestCase):
    def test_pair_weighting(self):
        self.assertEqual(metrics.pck([[0.05], [0.11, 0.2, 0.3]])["PCK@0.10"], 50)
        self.assertIsNone(metrics.pck([])["PCK@0.10"])

    def test_near_far(self):
        parts = metrics.split_distance(
            [
                {"new": [0.01, 0.25], "distance": [0.1, 0.21]},
                {"new": [0.01], "distance": [0.31]},
            ]
        )
        self.assertEqual(parts["far"]["PCK@0.10"], 50)
        self.assertEqual(parts["within_pair"]["pairs"], 1)
        self.assertEqual(parts["within_pair"]["far_minus_near_pp"]["PCK@0.10"], -100)
        self.assertEqual(
            metrics.split_distance([])["within_pair"]["far_minus_near_pp"], {}
        )

    def test_hidden(self):
        row = {
            "category": "cow",
            "src_imname": "a",
            "trg_imname": "b",
            "kps_ids": list(range(8)),
        }
        v, h = mining.partition(row)
        self.assertEqual(sorted(v + h), list(range(8)))
        self.assertFalse(set(v) & set(h))
        a = dict(row, src_imname="b", trg_imname="a")
        self.assertEqual((v, h), mining.partition(a))
        report = metrics.mining_metrics(
            [
                {
                    "raw": [0.01, 0.06, None, 0.3],
                    "keep": [True, False, False, False],
                    "missing_anchor": [False, True, False, False],
                    "category": "cow",
                    "kept_px": 3,
                    "before_px": 7,
                    "status": "ok",
                    "distance": [0.2] * 4,
                }
            ]
        )["all"]
        self.assertEqual(report["before"]["coverage_pct"], 75)
        self.assertEqual(report["after"]["coverage_pct"], 25)
        self.assertEqual(report["rejected"]["@0.10"]["correct"], 1)
        self.assertEqual(report["after_pair_minimum"]["count"], 0)

    def test_filter_no_targets(self):
        anchors = torch.tensor([[[5.0, 6.0], [1.0, 4.0]], [[8.0, 5.0], [4.0, 9.0]]])
        grid = torch.zeros((20, 20, 2))
        xy = torch.tensor([[[1, 2], [4, 5], [6, 7]], [[3, 4], [5, 6], [8, 9]]])
        with (
            patch.object(
                mining.flow, "compute_dense_flow", return_value=grid
            ) as estimate,
            patch.object(
                mining.flow, "flow_to_hsv", return_value=torch.ones(20, 20, 3)
            ),
            patch.object(mining.flow, "kmeans_bic", return_value=torch.arange(400) % 2),
            patch.object(
                mining.flow, "filter_clusters_by_keypoints", return_value=[1]
            ) as select,
            patch.object(mining.flow, "collect_matches", side_effect=[xy, xy[:, 1:]]),
        ):
            status, (target, keep, before, after, missing) = mining.mine(
                torch.ones(2, 8, 20, 20),
                torch.ones(2, 20, 20, dtype=torch.bool),
                anchors,
            )
        self.assertEqual((status, before, after), ("ok", 3, 2))
        self.assertEqual(target[2, 1].tolist(), [3, 4])
        self.assertFalse(keep[2, 1])
        self.assertTrue(keep[5, 4])
        self.assertTrue(torch.equal(estimate.call_args.kwargs["keypoints"], anchors))
        self.assertTrue(torch.equal(select.call_args.args[3], anchors))

    def test_decode_diy(self):
        a = torch.eye(16).reshape(16, 4, 4)
        result = experiment.diy_predict(
            a,
            a,
            torch.tensor([[105.0, 105.0], [735.0, 525.0]]),
            {"src_imsize": [840, 840], "trg_imsize": [840, 840]},
        )
        torch.testing.assert_close(
            result, torch.tensor([[105.0, 105.0], [735.0, 525.0]])
        )

    def test_resume(self):
        with TemporaryDirectory() as d:
            cases = [(str(i), False) for i in range(5)]

            def first(s):
                if s[0] == "3":
                    raise RuntimeError("interruption")
                return {"id": s[0]}

            with self.assertRaisesRegex(RuntimeError, "interruption"):
                runner.run_phase(Path(d), cases, 2, lambda: first, "mock", lambda: None)
            todo = []

            def again(s):
                todo.append(s[0])
                return {"id": s[0]}

            r = runner.run_phase(Path(d), cases, 2, lambda: again, "mock", lambda: None)
            self.assertEqual(len(r), 5)
            self.assertEqual(todo, ["2", "3", "4"])
            self.assertEqual(runner.run_phase(Path(d), cases, 2, None, "mock", None), r)

    @unittest.skipUnless(shutil.which("rclone"), "requires local rclone")
    def test_drive_lifecycle(self):
        with TemporaryDirectory() as temp:
            local = Path(temp) / "local"
            remote = Path(temp) / "remote"
            with (
                patch.dict(os.environ, RCLONE_CONFIG=os.devnull),
                patch.multiple(
                    st,
                    RUN_ID="e0-e4-01",
                    RUN=local,
                    RR=str(remote),
                    LOG=Path(temp) / "log",
                ),
            ):
                st.restore()
                st.write(local / "config.json", {"git": st.git_sha()})
                st.write(local / "summary.json", {"E0": 1})
                st.snapshot()
                self.assertFalse((remote / "DONE.json").exists())
                st.snapshot(final=True)
                local.rename(Path(temp) / "previous")
                st.restore()
                with (
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(runner, "pairs", side_effect=AssertionError),
                ):
                    runner.main()
                (local / "summary.json").write_text("{}")
                with self.assertRaises(RuntimeError):
                    st.check_run()


if __name__ == "__main__":
    unittest.main()
