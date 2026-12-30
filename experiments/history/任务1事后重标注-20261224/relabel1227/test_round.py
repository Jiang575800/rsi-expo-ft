"""本地确定性检查，无需 GPU 或云端连接。"""
import unittest
from unittest.mock import patch
import tempfile
import scale, worker, harvest, report
from protocol import *

class Checks(unittest.TestCase):
    def test_plan(self):
        plan=scale.manifest()
        self.assertEqual(json.loads(json.dumps(plan)),read(HOME/'plan.json'))
        for file,h in read(HOME/'versions.json').items():self.assertEqual(h,digest(HOME/file))
        names=plan['监督覆盖组']+plan['扩样组']
        self.assertEqual(len(set(names)),73)
        self.assertEqual(len(names)*150,10950)
        self.assertEqual(sum(QUOTAS.values()),52)
        self.assertTrue(set(QUOTAS).isdisjoint(range(20,50)))
        with self.assertRaises(ValueError):harvest.key(1,20,1)
        seeds=[harvest.key(p,i,j) for p in POOLS for i in QUOTAS for j in range(1,LIMIT+1)]
        self.assertEqual(len(set(seeds)),4800)
        self.assertTrue(set(seeds).isdisjoint(pilot.EVAL+EVAL+TRAIN+pilot.TRAIN))
        self.assertTrue(set(EVAL).isdisjoint(pilot.EVAL))

    def test_scheduling(self):
        for s in TRAIN:
            a,ma=schedule(s,65)
            b,mb=schedule(s,260)
            self.assertTrue(np.all(np.bincount(a.flatten())==4))
            self.assertTrue(np.all(np.bincount(b.flatten())==1))
            self.assertEqual(ma.shape,(130,6))
            self.assertTrue(np.array_equal(ma,mb))
            self.assertTrue(all(len(set(row))==6 for row in ma))
        rows=[dict(init=i) for i,q in QUOTAS.items() for _ in range(q)]
        for p in POOLS:
            idx=harvest.subset(rows,p)
            self.assertEqual(Counter(rows[k]['init'] for k in idx),{i:q//4 for i,q in QUOTAS.items()})
            self.assertEqual(len(set(idx)),13)

    def test_windows(self):
        rows=[dict(step=t,closed=True,placed=t==100,contact=t>=50,double_contact=t>=50,
            cabinet_contact=False,bowl_height=1+(t>=70)*.06,state=str(t)) for t in range(1,101)]
        d=dict(success=True,rows=rows)
        self.assertEqual(select(d)[1]['starts'],[5,15,40,65,90])
        rows[10]['closed']=False
        self.assertEqual(select(d)[0],'重开')
        rows[10]['closed']=True
        rows[52]['bowl_height']=1.06
        self.assertEqual(select(d)[0],'窗口重叠')
        rows[1]['contact']=True
        self.assertEqual(select(d)[0],'提前放碗或触碗')

    def test_effects(self):
        a=np.ones((15,30,5),int)
        self.assertTrue(report.contrast(a,3)['各池各训练种子边际均正且布局下界为正'])
        a[:5]*=-1
        self.assertFalse(report.contrast(a,3)['各池各训练种子边际均正且布局下界为正'])
        self.assertNotIn('救回',report.contrast(a*2,3,True))
        self.assertEqual(report.contrast(a,3)['依次剔除一池百分点'],[100.,0.,0.])

    def test_dispatch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            (home/'staged').mkdir()
            (home/'staged/verified.json').touch()
            (home/'verified-coverage.json').touch()
            for s in TRAIN:(home/f'partial-through-{s}.json').touch()
            visited=[]
            with patch.multiple(scale,HOME=home,plan_check=lambda:None,coverage_result=lambda:None,
                    log=lambda *args,**kw:None,ready=lambda x:True,acquire=lambda p:True,
                    ensure=lambda spec:visited.append(spec[0]),report_scale=lambda p:None):
                scale.main()
            self.assertEqual(len(visited),66)
            self.assertEqual(set(visited),set(scale.manifest()['扩样组']))

    def test_worker_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            pilot.write_json(folder/'verified.json',dict(records=[{}]*52))
            def dry():
                self.assertEqual(pilot.STEPS,130)
                self.assertEqual(pilot.EVAL,EVAL)
                self.assertTrue(np.array_equal(pilot.schedule(721)[0],schedule(721,260)[0]))
            with patch.object(worker,'originals',lambda:None),patch.object(sys,'argv',[]),patch.multiple(
                pilot,STEPS=65,EVAL=pilot.EVAL,TRAIN=pilot.TRAIN,read_cache=pilot.read_cache,schedule=pilot.schedule,main=dry):
                worker.run_job('scale','replay',721,folder,folder/'dry')

if __name__=='__main__':unittest.main()
