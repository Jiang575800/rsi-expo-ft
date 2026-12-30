"""本地协议验证，仅用合成回合和临时数据。"""
import sys, unittest, tempfile, datetime, hashlib, copy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import holdout as h

class FakeEnv:
    def __init__(self,config,*,split,seed):
        assert seed==42 and split=='test' and config.test_init_ids==list(range(20,50))
        self._sim=NS(env=NS(parsed_problem={'goal_state':[['in'],['close']]},_eval_predicate=lambda g:self.n>=(2 if g[0]=='in' else 4)))
        self.n=0
    def reset(self,i):self.n=0;return i
    def step(self,action):self.n+=1;return self.n

class FakeDriver:
    @staticmethod
    def evaluate(agent,tasks,episodes,seed,replan,split,*,sft_only,env_factory):
        assert seed in (1042,2042,3042) and not sft_only and split=='test' and episodes==1 and replan==5
        task=tasks[0];i,=task.config.test_init_ids
        env=env_factory(task.config,split=split,seed=seed)
        assert env.reset(i)==i
        for k in range(4):env.step([float(k)]*7)
        return dict(tasks={task.id:dict(trials=[dict(init_id=i,steps=4,command=task.main_command,success=True)])},
                    sft_only=False,split='test',teacher_calls=0)

class TestHoldout(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.tmp.cleanup)
        p=patch.object(h,'HERE',Path(self.tmp.name));p.start();self.addCleanup(p.stop)
        self.plan=dict(code='a'*64,checkpoints={k:dict(proof=dict(full=k)) for k in h.CLS})
        self.task=NS(id='t5',config=NS(test_init_ids=list(h.IDS)),main_command='t5')
    def simulated(self,seed,label,i):
        return h.one_trial(FakeDriver,FakeEnv,None,self.task,(i-20)%3,seed,label,i,self.plan)
    def test_shards(self):
        allrows=[(s,k,i) for g in range(3)for s,k,ids in h.pending(self.plan,g) for i in ids]
        self.assertEqual(len(allrows),360)
        self.assertEqual(set(allrows),{(s,k,i)for s in (1042,2042,3042)for k in ('A060','C060','C180','C000') for i in range(20,50)})
        self.assertTrue(all(len(h.shard(g))==10 for g in range(3)))
        self.assertRaises(RuntimeError,h.row_path,42,'C060',20)
        self.assertRaises(RuntimeError,h.row_path,1042,'C085',20)
        self.assertRaises(RuntimeError,h.row_path,1042,'A060',10)
    def test_protocol(self):
        a=self.simulated(1042,'C060',20)
        self.assertEqual((a['入屉'],a['关屉'],a['整任务成功'],a['步']),(2,4,True,4))
        self.assertEqual(self.task.config.test_init_ids,list(range(20,50)))
        self.assertEqual(a['动作种子'],1042)
        self.assertEqual(a['环境种子'],42)
        self.assertRaises(RuntimeError,h.one_trial,FakeDriver,FakeEnv,None,self.task,2,1042,'C060',20,self.plan)
        self.assertRaises(RuntimeError,h.valid,dict(a,教师调用=1),self.plan,1042,'C060',20)
    def test_resume(self):
        s,k,ids=next(h.pending(self.plan,1))
        x=self.simulated(s,k,ids[0]);p=h.row_path(s,k,ids[0])
        h.store(p,x,immutable=True)
        self.assertEqual(next(h.pending(self.plan,1)),(s,k,ids[1:]))
        self.assertRaises(RuntimeError,h.store,p,dict(x,初态=49),True)
        self.assertEqual(h.read(p),x)
        h.store(p,dict(x,模型='坏权重'))
        self.assertRaises(RuntimeError,list,h.pending(self.plan,1))
    def test_pairs(self):
        for g in range(3):
            for seed,label,ids in list(h.pending(self.plan,g)):
                for i in ids:
                    row=self.simulated(seed,label,i)
                    if label=='A060' and i==31:row['整任务成功']=False
                    h.store(h.row_path(seed,label,i),row,immutable=True)
        r=h.aggregate(self.plan)
        self.assertTrue(r['全量完成'])
        self.assertEqual(r['已完成'],360)
        for seed in r['分种子'].values():
            x=seed['按相同初态配对']['A060→C060']
            self.assertEqual((x['转成功'],x['转失败'],x['配对数']),([31],[],30))
            self.assertAlmostEqual(x['完整30局净增比例'],1/30)
    def test_partial(self):
        for label,i in [('A060',20),('A060',21),('C060',21),('C060',23)]:
            h.store(h.row_path(1042,label,i),self.simulated(1042,label,i),immutable=True)
        x=h.aggregate(self.plan)['分种子']['1042']['按相同初态配对']['A060→C060']
        self.assertEqual(x['配对初态'],[21])
        self.assertIsNone(x['完整30局净增比例'])
    def test_queue(self):
        pre=dict(组='C',训练局数=180,更新=510,优化器更新={'actor':0,'critic':5100,'editor':510,'temperature':510})
        q={'phase':'全部完成','child':None}
        h.admission(pre,q,pre)
        for row in [dict(pre,训练局数=179),dict(pre,组='B'),dict(pre,更新=509)]:
            self.assertRaises(RuntimeError,h.admission,row,q,row)
        self.assertRaises(RuntimeError,h.admission,pre,dict(q,child=7),pre)
        self.assertRaises(RuntimeError,h.admission,pre,dict(q,phase='逐局验收'),pre)
        self.assertRaises(RuntimeError,h.admission,pre,q,dict(pre,额外=True))
    def test_deadline(self):
        self.assertEqual(h.DEADLINE,1798588800)
        with patch.object(h.time,'time',return_value=1798588770):
            self.assertFalse(h.time_ok(35))
            self.assertTrue(h.time_ok(10))
            (h.HERE/'STOP').touch()
            self.assertFalse(h.time_ok(0))
    def test_free(self):
        raw='\n'.join(f'{g}, {u}, 81920, 1, 81000' for g,u in enumerate(h.GPU_IDS))
        self.assertEqual(len(h.inventory(raw)),3)
        self.assertRaises(RuntimeError,h.inventory,raw.replace(' 1, 81000',' 12000, 69920',1))
        self.assertRaises(RuntimeError,h.inventory,raw.replace(h.GPU_IDS[2],'wrong'))
        self.assertRaises(RuntimeError,h.inventory,raw.splitlines()[0])
    def test_args(self):
        base=['--fsdp_devices=3','--run_name=C','--libero_episode_budget=180','--batch_size=32','--libero_manifest=/bad','--checkpoint_model']
        a=h.arguments(base,Path('t'),Path('t/manifest'))
        self.assertTrue({'--fsdp_devices=1','--resume','--libero_eval_only','--libero_manifest=t/manifest','--batch_size=32'}<=set(a))
        self.assertFalse(any(k in a for k in ('--checkpoint_model','--run_name=C','--libero_episode_budget=180')))
        self.assertRaises(RuntimeError,h.arguments,base+['--decision_enabled'],Path('t'),Path('t/manifest'))

if __name__=='__main__':unittest.main(verbosity=2)
