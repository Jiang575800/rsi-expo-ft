"""离线断言。测试用例仅验证程序，不写入实验回执。"""
import unittest
from compare import compare
from verify_rl import inspect_switches
import test_dynamic
from stage import checked

class TestReview(unittest.TestCase):
    def test_no_changes(self):
        d=test_dynamic.TestDynamic().play(31,"MMM")
        self.assertEqual(inspect_switches({1:d})['count'],0)

    def test_early_recovery(self):
        d=test_dynamic.TestDynamic().play(71,"PCMMMPM")
        d['success']=False
        for n,x in enumerate(d["rows"],1):x.update(step=n,closed=n>=57)
        s=inspect_switches({1:d})
        self.assertEqual((s["count"],s["unstable"],s["early"],s["back_before_closed"],s["later_closed"]),(2,2,1,1,1))

    def test_pairs(self):
        base={(i,k):dict(success=i%2,n=200,start=str(i)) for k in (812701,812702) for i in range(20,50)}
        dyn={k:v.copy() for k,v in base.items()}
        self.assertEqual(compare(base,dyn)["interval_pp"],[0.,0.])
        for k,s in [(20,1),(21,0),(22,1)]:dyn[k,812701]["success"]=s
        m=compare(base,dyn)
        self.assertEqual([m[k] for k in ("rescued","lost","delta_pp")],[2,1,1.67])
        dyn[20,812702]["start"]="changed"
        with self.assertRaises(AssertionError):compare(base,dyn)
        del dyn[20,812702]
        with self.assertRaises(AssertionError):compare(base,dyn)

    def test_pins(self):
        self.assertEqual(len(checked()),8)
