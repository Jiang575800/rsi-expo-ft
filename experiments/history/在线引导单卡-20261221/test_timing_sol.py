"""仅用合成双视角和稀疏实验的 CPU 环境，验证选令与回放之间的交叉校验。"""

import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import sparse as s
import timing_sol as t
from test_sparse import Base, Env


class Cameras(Base):
    @staticmethod
    def frame_pair(step):
        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data)))

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes([0, step, 0, 0, 0, 0, step]))) + chunk(b"IEND", b""))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.obs = self.root / "obs/full-142-20"
        self.batch = self.root / "trials/full-142"
        self.answers = []

    def ask(self, init, seed, step, mode, frames):
        row = dict(init_id=init, seed=seed, step=step, mode=mode, model="gpt-6.2-sol",
                   actual_model="gpt-6.2-sol", effort="low", version=t.online_sol.VERSION,
                   status="completed", choice="PUT" if step == self.cut else "MAIN",
                   request_hash=t._digest(t.online_sol.make_request(mode, frames)),
                   cached=False, call=len(self.answers) + 1)
        self.answers.append(row)
        return dict(row, cached=True, replayed=True)

    def fixture(self, cut=100, end=158):
        self.cut = cut
        for arm in "CA":
            run = s.rollout(Cameras, None, lambda: Env(end), 20, 142, arm, teacher=self,
                            frames_dir=self.batch / "frames" / f"0000-{arm}")
            run["event"] = dict(stage="full", seed=142, index=0, init=20, policy_seed=142,
                                arm=arm, cap=250, entry=list(s.ENTRY), length=50, version=s.VERSION)
            s._atomic(self.batch / "episodes" / f"0000-{arm}.json", run)
        checks = [x for x in s.ENTRY if x < end]
        n = min(end, max(s.ENTRY))
        s._atomic(self.obs / "complete.json", dict(stage="full", seed=142, init=20, checks=checks, steps=n))
        s._atomic(self.obs / "path.json",
                  dict(keys=[b["key"] for b in run["blocks"] if b["step"] < n],
                       rows=[[a["action"], a["state"]] for a in run["rows"][:n]]))
        for step in checks:
            hashes = []
            for lag in (20, 10, 0):
                png = Cameras.frame_pair(step - lag)
                s._atomic(self.obs / f"{step-lag}.png", png)
                hashes.append(hashlib.sha256(png).hexdigest())
            s._atomic(self.obs / f"{step}.json", dict(step=step, seed=142, init_id=20, sha=hashes))
        db = {"full-142-20": self.answers}
        self.sha = t._digest(db)
        s._atomic(self.root / "control/receipt_index.json", {"决策摘要": self.sha})
        s._atomic(self.root / "decisions" / f"pack{self.sha[:14]}.json", db)
        self.ledger = self.root / "trials/Sol请求.jsonl"
        self.ledger.write_text("".join(json.dumps(dict(r, call=f"strict-{r['call']}")) + "\n"
                                        for r in self.answers))

    def load(self):
        with patch.multiple(t, SEEDS=(142,), INITS=(20,), FULL_SHA=self.sha):
            return t.load_choices(self.root)[142, 20]

    def test_first_put(self):
        self.fixture()
        self.assertEqual(self.load(), dict(cut=100, checks=[85, 100], choices=["MAIN", "PUT"],
                                           hashes=[x["request_hash"] for x in self.answers]))

    def test_early_termination(self):
        self.fixture(cut=None, end=158)
        result = self.load()
        self.assertIsNone(result["cut"])
        self.assertEqual(result["checks"], [85, 100, 115, 140])
        self.assertEqual(result["choices"], ["MAIN"] * 4)

    def test_missing_or_post_cut_question(self):
        self.fixture()
        for bad in (self.answers[1:], self.answers + [dict(self.answers[0], step=115)]):
            with self.assertRaisesRegex(ValueError, "截断"):
                t._case(self.root, 142, 20, bad)

    def test_ledger_disagreement(self):
        self.fixture()
        self.ledger.write_text(self.ledger.read_text().replace("PUT", "MAIN"))
        with self.assertRaisesRegex(ValueError, "账本"):
            self.load()

    def test_image_or_receipt_change(self):
        self.fixture()
        for file in (self.obs / "65.png", self.batch / "frames/0000-C/100-1.png",
                     self.batch / "frames/0000-C/085.json"):
            original = file.read_bytes()
            file.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                self.load()
            file.write_bytes(original)

    def test_bad_key_and_prefix(self):
        self.fixture()
        path = self.batch / "episodes/0000-C.json"
        for field in ("blocks", "rows"):
            run = s._read(path)
            original = path.read_bytes()
            if field == "blocks":
                run["blocks"][-1]["key"] = [99]
            else:
                run["rows"][15]["action"][0] = -1
            s._atomic(path, run, update=True)
            with self.assertRaisesRegex(ValueError, "共同前缀"):
                self.load()
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
