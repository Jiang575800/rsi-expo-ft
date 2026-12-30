import unittest, tempfile, time
from pathlib import Path
from qplan import Plan, read, save
from qextension import checks


class Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for f in ["queue", "receipts"]:
            (root / f).mkdir()
        for f in ["qjoint.py", "qstress.py", "qstress_final.py"]:
            (root / f).touch()
        save(
            root / "budget.json",
            dict(end=time.time() + 180000, final=time.time() + 170000),
        )
        self.p = p = Plan(root)
        p.results = {}
        for seed, end in [(142, 520), (242, 260), (242, 520)]:
            for a, value in zip("BLR", ((15, 14, 14) if seed == 142 else (14, 16, 15))):
                k = f"100_{a}_{seed}_{end}"
                p.done[k] = {}
                p.results[k] = {"260": value}

    def test_start(self):
        p = self.p
        self.assertFalse(checks(p))
        self.assertEqual(p.ev["原始结论"]["对两对照平均净胜"], [0.5, 0.5])
        self.assertTrue((p.q / "070_prepare.json").is_file())
        p.done["070_prepare"] = {"seconds": 175}
        self.assertFalse(checks(p))
        j = read(p.q / "071_joint_142_260_BLR.json")
        self.assertEqual(j["requires"], [f"100_{a}_142_520" for a in "BLR"])
        self.assertEqual(j["reserve"], 3240)
        p.failed = ["071_joint_142_260_BLR"]
        self.assertFalse(checks(p))
        self.assertTrue((p.q / "071_joint_242_260_BLR.json").exists())

    def test_no_time(self):
        self.p.left = 5
        self.assertTrue(checks(self.p))
        self.assertFalse(list(self.p.q.iterdir()))


if __name__ == "__main__":
    unittest.main()
