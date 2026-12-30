"""基于已复演的真实历史回执，检查语言标签不能跨阶段、覆盖失败或替换动作。"""

import gzip, json, unittest
from copy import deepcopy
from pathlib import Path
from contract import validate, tag, schedule

HERE = Path(__file__).resolve().parent


class VerifySamples(unittest.TestCase):
    def load(self, i):
        seed = {12: 342, 9: 542}[i]
        (review,) = [
            x for x in json.loads((HERE / "回执/old-checked.json").read_bytes())["reviews"] if x["id"] == i
        ]
        with gzip.open(HERE.parent / "任务1事后重标注-20261224" / f"early-{seed}.json.gz") as f:
            (d,) = [x for x in json.load(f) if x["init"] == i and x["arm"] == "C"]
        return d, review

    def test_success(self):
        d, r = self.load(12)
        windows = validate(d, r, d["sha256"])["windows"]
        self.assertEqual({x["label"] for x in windows}, {"CLOSE", "PUT"})
        for x in windows:
            self.assertEqual(x["actions_sha"], tag(d["rows"][x["start"] : x["last"]]))
            self.assertEqual(x["last"] - x["start"], 10)
            self.assertTrue(x["range"][0] <= x["start"] and x["last"] <= x["range"][1])
        (late,) = [x for x in windows if x["event"] == "上柜"]
        self.assertEqual(late["last"], 214)
        self.assertIn("and put", late["online"][0])
        self.assertEqual(len(schedule(windows)), 5)

    def test_mislabel(self):
        d, r = self.load(9)
        a = validate(d, r, d["sha256"])
        self.assertEqual([v["valid"] for v in a["events"]], [True, False])
        self.assertFalse(a["windows"])
        with self.assertRaises(ValueError):
            schedule(a["windows"])

    def test_wrong_source(self):
        d, r = self.load(12)
        with self.assertRaises(ValueError):
            validate(d, r, "wrong")

    def test_missing_label(self):
        d, r = self.load(12)
        r["events"] = []
        self.assertFalse(validate(d, r, d["sha256"])["windows"])

    def test_static_or_short(self):
        d, r = self.load(12)
        r["events"][0]["start"] = 120
        r["events"][1]["start"] = 210
        self.assertFalse(validate(d, r, d["sha256"])["windows"])

    def test_premature_put(self):
        d, r = self.load(12)
        r["events"][1]["evidence"] = 200
        a = validate(d, r, d["sha256"])
        self.assertFalse(a["events"][1]["valid"])
        with self.assertRaises(ValueError):
            schedule(a["windows"])

    def test_no_switch(self):
        d, r = self.load(12)
        d["cut"] = None
        self.assertFalse(validate(d, r, d["sha256"])["windows"])

    def test_outside_train(self):
        d, r = self.load(12)
        d["init"] = r["id"] = 20
        with self.assertRaises(ValueError):
            validate(d, r, d["sha256"])

    def test_no_duplicate(self):
        d, r = self.load(12)
        r["events"] += deepcopy(r["events"])
        a = validate(d, r, d["sha256"])
        self.assertEqual(sum(x["valid"] for x in a["events"]), 2)


if __name__ == "__main__":
    unittest.main()
