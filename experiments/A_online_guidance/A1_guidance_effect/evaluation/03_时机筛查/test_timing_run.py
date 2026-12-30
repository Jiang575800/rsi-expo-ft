"""时机判据、干预时序、配对复用回归。"""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_sparse import Base, Env
import timing_run as tr


def demo(n=250, closed_at=66):
    return dict(step=n, rows=[dict(step=t, closed=t>=closed_at, distance=.12,
                contact=False, placed=False, bowl_height=.85) for t in range(1,n+1)])


class TimingTest(unittest.TestCase):
    def test_filters(self):
        a = demo()
        self.assertEqual(tr.first_closed(a), 70)
        self.assertEqual(tr.classify(a), "slow")
        a["rows"][95]["distance"] = .07
        self.assertEqual(tr.classify(a), "slow")
        a["rows"][99]["distance"] = .1
        self.assertEqual(tr.classify(a), "moving")
        a["rows"][99]["closed"] = False
        self.assertEqual(tr.classify(a), "unclosed")
        self.assertEqual(tr.classify(demo(100)), "ended")

    def test_recheck(self):
        a = demo()
        a["rows"][114]["distance"] = .08
        a["rows"][129]["closed"] = False
        p = tr.plan(a, 'fresh', None)
        self.assertEqual([p[k] for k in ("G100","W115","W130","R115","R130")],
                         [100,115,130,None,None])
        for row in a["rows"][100:]:
            row.update(closed=True,distance=.55)
        p = tr.plan(a,'fresh',None)
        self.assertEqual([p[k] for k in ("G100","W115","W130","R115","R130")],
                         [100,115,130,115,130])

    def test_delay(self):
        a = demo()
        for k,v in (("contact",True),("closed",False),("bowl_height",.87),("distance",.1)):
            a = demo()
            a["rows"][89][k]=v
            p = tr.plan(a,'original',85)
            self.assertEqual([p[k] for k in ("D0","D15","D30","P15","P30","SOL","SOL15","SAFE")],
                             [70,85,100,85,None,85,100,85])
        self.assertEqual(tr.plan(demo(115),'anchor',None),
                         dict(A=None,SOL=None,NOW=100,WAIT15=None,WAIT30=None))
        self.assertIsNone(tr.plan(demo(250,196),'fresh',None)['D15'])

    def test_windows(self):
        a = demo()
        a.update(success=True, cut=115)
        for row in a["rows"][148:]:
            row["bowl_height"] += .02
        v = tr.summary(a,100)
        self.assertEqual((v["lift50"],v["lift75"]), (False,True))

    def test_agenda(self):
        rows = list(islice(tr.agenda(), 100))
        self.assertEqual([k for mode,k,_ in rows if mode=='fresh'][:8],
                         [2200042 + 100*j for j in range(8)])
        self.assertEqual(len(set(k for _,k,_ in rows)),100)

    def test_fresh_and_resume(self):
        class Wrapped(Env):
            def read(self, obs):
                return dict(super().read(obs),distance=.23)
        class AgentBase(Base):
            @staticmethod
            def sample(agent, key, obs, prompt):
                # 模拟真实 JAX 数组的 tolist() 会统一返回 Python 标量。
                return Base.sample(agent, [int(x) for x in key], obs, prompt)
        args = ((AgentBase,None,Wrapped),{},'fresh',2200042,2200042,21)
        with TemporaryDirectory() as d, patch.object(tr,'OUT',Path(d)), patch.object(tr,'gate'), \
                patch('timing_frames.collect',lambda f,path:f),redirect_stdout(StringIO()):
            x=tr.run_case(*args)
            self.assertEqual(x["arms"]["F100"],x["arms"]["G100"])
            self.assertEqual(x["arms"]["W115"]["cut"],115)
            self.assertEqual(len(list(Path(d).rglob('B*.json'))),6)
            with patch('timing_branch.branch',side_effect=AssertionError('重复执行')):
                self.assertEqual(x,tr.run_case(*args))

    def test_restore_and_reject_mismatched_state(self):
        from timing_check import restore_views
        from timing_frames import STEPS
        a = tr.s.rollout(Base,None,Env,21,2200042,"A")
        with TemporaryDirectory() as d, patch.object(tr.s,"_frame",side_effect=lambda obs: str(obs).encode()):
            case=Path(d)/'batches/fresh-2200042/21'
            tr.s._atomic(case/'item.json',dict(session='one',init=21,arms=dict(A=dict(step=a['step']))))
            tr.s._atomic(case/'one/A.json',a)
            for n in STEPS:
                if n!=95:
                    tr.s._atomic(case/f'one/frames/{n}.png',str(n).encode())
            restore_views((Base,None,Env),Path(d),lambda *a,**kw:None)
            self.assertEqual((case/'one/frames/95.png').read_bytes(),b'95')
            with patch.object(Base,'fingerprint',return_value='不同'),self.assertRaises(ValueError):
                a['rows'][5]['state']='不同'
                tr.s._atomic(case/'item.json',dict(session='two',init=21,arms=dict(A=dict(step=a['step']))),update=True)
                tr.s._atomic(case/'two/A.json',a)
                restore_views((Base,None,Env),Path(d),lambda *a,**kw:None)
            self.assertFalse((case/'two/frames/95.png').exists())

    def test_branch_rejects_changed_control(self):
        a=tr.s.rollout(Base,None,Env,21,2200042,"A")
        a['rows'][100]['action'][2]=0.5
        with self.assertRaisesRegex(ValueError,'主令动作块'):
            tr.timing_branch.branch(Base,None,Env,a,100,check_control=True)
