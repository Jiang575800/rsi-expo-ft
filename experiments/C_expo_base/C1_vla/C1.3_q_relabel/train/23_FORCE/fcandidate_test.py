"""无 GPU 的合成样例验收。不访问或修改真实任务目录。"""

import copy
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import fcandidate as fc


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.row = {"episode": 2, "start": 5, "row": 5404}
        self.history = np.linspace(-1, 1, 35, dtype=np.float32).reshape(5, 7)
        self.obs = np.arange(12, dtype=np.float32)
        self.state = np.linspace(-0.7, 0.7, 32, dtype=np.float32).reshape(1, 32)
        self.inputs = {"critic_obs": self.obs, "critic_states": self.state}
        self.samples = np.linspace(-1.4, 1.4, 280, dtype=np.float32).reshape(4, 10, 7)
        self.clipped = np.clip(self.samples, -1, 1)
        self.q = np.array(
            [0, 0, 0.1, 0.100001, 0.25, 0.1, 0.2, 0.3, 0.4], dtype=np.float32
        ).astype(float)
        pre = np.concatenate([self.history[None], self.clipped[:, :5]]) * 2
        self.record = {
            "obs_sha": fc.sha(self.obs.tobytes()),
            "state_sha": fc.sha(self.state.tobytes()),
            "key": [2, 5],
            "raw": self.history.tolist(),
            "sft_raw": self.samples[:, :5].tolist(),
            "normalized": np.concatenate([pre, self.samples[:, :5]]).tolist(),
            "scores": {"main": {"q": self.q.tolist()}},
        }
        self.scorer = SimpleNamespace(
            key=[],
            state=None,
            context=lambda j, t: ({}, self.history, self.inputs),
            actor=SimpleNamespace(
                sample_actions=self.propose, process_transformed_outputs=lambda a: a
            ),
            replay=SimpleNamespace(
                _preprocess_single_transition=lambda x: {
                    "actions": x["actions"] * 2,
                    "state": self.state[0],
                }
            ),
            normalize=lambda obs, arr, x: arr * 2,
            evaluate=lambda x, arr, name: (self.q.copy(), np.tile(self.q, (10, 1))),
        )

    def propose(self, x, state, key, train, num_samples):
        self.assertIs(x, self.inputs)
        self.assertFalse(train)
        self.assertEqual(num_samples, 4)
        return self.samples.copy(), None

    def regenerate(self, record=None):
        jax = SimpleNamespace(random=SimpleNamespace(fold_in=lambda key, i: [*key, i]))
        with patch.dict("sys.modules", {"jax": jax}):
            return fc.regenerate(
                self.scorer, self.row, self.record if record is None else record, 0.1
            )

    def test_strict_gate_and_stable_top(self):
        g, t, w = fc.policy([1, 1, 1, 1, 1], 0.5)
        self.assertFalse(g)
        self.assertEqual(t, 0)
        np.testing.assert_array_equal(w, [0.25] * 4)
        g, t, w = fc.policy([0, 0, 1, 2, 1], 0.5)
        self.assertTrue(g)
        self.assertEqual(t, 2)
        self.assertEqual(w[0], 0)
        self.assertGreater(w[1], 0)
        self.assertEqual(w[1], w[3])
        self.assertAlmostEqual(sum(w), 1)
        with self.assertRaises(fc.Difference):
            fc.policy([0, 0, 1, 2, 1], 0)

    def test_pilot_strata(self):
        blocks = [
            {"row": i, "phase": i // 12, "gate": (i % 12 < 8), "exposure": 1}
            for i in range(48)
        ]
        selected = fc.pilot({"blocks": blocks})
        self.assertEqual(selected, fc.pilot({"blocks": blocks[::-1]}))
        self.assertEqual(len({x["row"] for x in selected}), 32)
        for stage in range(4):
            gated = [x["gate"] for x in selected if x["phase"] == stage]
            self.assertEqual((len(gated), sum(gated)), (8, 6))

    def test_ten_step_storage_and_tamper(self):
        report, data = self.regenerate()
        fc.freeze(report)
        self.assertTrue(report["clip_all"] > report["clip_prefix"] > 0)
        np.testing.assert_array_equal(data["actions"], self.clipped * 2)
        np.testing.assert_array_equal(data["observed"], self.history * 2)
        blob = fc.npz_bytes([data])
        with np.load(io.BytesIO(blob), allow_pickle=False) as src:
            arrays = {k: src[k] for k in src.files}
        row = dict(
            self.row,
            key=[2, 5],
            q=self.q[0],
            ref_q=self.q[1:5].tolist(),
            action_sha=fc.sha(self.history.tobytes()),
            state_sha=self.record["state_sha"],
        )
        fc.validate_arrays(arrays, [row])
        for key in (
            "q",
            "q_recomputed",
            "clipped",
            "state",
            "recorded_raw",
            "key",
            "rows",
        ):
            with self.subTest(key=key), self.assertRaises(fc.Difference):
                wrong = arrays[key].copy()
                wrong.flat[0] += 1
                fc.validate_arrays({**arrays, key: wrong}, [row])

    def test_changed_prefix_rejected(self):
        for k in ("key", "raw", "state_sha", "obs_sha", "normalized", "sft_raw"):
            rec = copy.deepcopy(self.record)
            if k.endswith("_sha"):
                rec[k] = "wrong"
            elif k == "key":
                rec[k][0] += 1
            elif k == "raw":
                rec[k][0][0] += 1
            else:
                rec[k][1][0][0] += 0.00001
            with self.subTest(key=k), self.assertRaises(fc.Difference):
                self.regenerate(rec)

    def test_small_q_rank_change_rejected(self):
        rec = copy.deepcopy(self.record)
        scores = rec["scores"]["main"]["q"]
        scores[2], scores[3] = scores[3], scores[2]
        with self.assertRaises(fc.Difference) as ctx:
            self.regenerate(rec)
        self.assertTrue(ctx.exception.details["q_close"])
        self.assertFalse(ctx.exception.details["rank_exact"])

    def test_old_file_never_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "old"
            fc.publish(path, b"original")
            fc.publish(path, b"original")
            with self.assertRaises(fc.Difference):
                fc.publish(path, b"changed")
            self.assertEqual(path.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
