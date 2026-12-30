"""使用小型假环境逐条检查配对、阶段识别和掉线续跑。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import stage_run as g
import stage_watch as watch

class Arr(list):
    def tolist(self):
        return [int(v) for v in self]


class FakeBase:
    initial_key=staticmethod(lambda seed,i:Arr([seed,i,0]))
    token_digest=staticmethod(lambda agent,obs,cmd:cmd)
    fingerprint=staticmethod(lambda env,obs:[env.i,obs,env.last])
    @staticmethod
    def sample(agent,key,obs,cmd):
        return [Arr([int(cmd!="MAIN")]+[0]*6) for _ in range(5)], Arr([int(key[0]),int(key[1]),int(key[2])+1])


class Env:
    def __init__(self,task=5,stop=100):
        self.task=task
        self.cap=stop
        self._sim=SimpleNamespace(env=self)
        self.parsed_problem={"goal_state":list(reversed(g.GOALS[task]))}
        self.objects_dict={g.B:object()}
        self.object_states_dict={g.B:SimpleNamespace(get_geom_state=lambda:dict(pos=[0,0,self.z]))}
        self.robots=[SimpleNamespace(gripper=SimpleNamespace(important_geoms=dict(left_finger=0,right_finger=1)))]
    def reset(self,init_id):
        self.i=init_id
        self.k=self.last=0
        self.z=.8
        self.fingers=[False,False]
        return self.k
    def step(self,a):
        self.last=a[0]
        self.k+=1
        done=self.k==85 and self.i!=22
        return self.k,0,done,self.k>=self.cap and not done
    def check_contact(self,f,b):
        return self.fingers[f]
    def _eval_predicate(self,p):
        if self.task==2 or p==g.GOALS[self.task][-1]:
            return self.k==85 and self.i!=22
        return self.k>({20:20,21:30,22:999}.get(self.i,35))
    def close(self):pass


class TestStage(unittest.TestCase):
    def test_goal_order_and_proxy(self):
        for n in (1,5,45,63):
            env=Env(n)
            env.reset(20)
            sensor=g.Goals(env,n)
            env.k=21
            self.assertTrue(sensor.observe()['stage'])
            self.assertFalse(sensor.observe()['target'])
            env.k=85
            self.assertTrue(sensor.native(sensor.observe()))
        env=Env(2)
        env.reset(20)
        obj=g.Goals(env,2)
        env.z=.83
        env.fingers=[True,False]
        self.assertFalse(obj.observe()['stage'])
        env.fingers=[True,True]
        self.assertTrue(obj.observe()['stage'])
        self.assertFalse(obj.native(obj.observe()))
        env.k=85
        env.fingers=[False,False]
        self.assertTrue(obj.native(obj.observe()))

    def test_earliest_aligned_stable(self):
        seq=[dict(stage=v) for v in [1,1,1,1,0,0,1,1,1,1,1,1,1,1,1,1]]
        self.assertEqual(g.first(dict(rows=seq,step=16)),15)
        self.assertIsNone(g.first(dict(rows=seq,step=15)))

    def test_swap_resume_and_no_trigger(self):
        cfg=SimpleNamespace(task_id=5,eval_max_episode_steps=100,main_command="MAIN")
        model=(FakeBase,None,Env)
        with TemporaryDirectory() as temp, patch.object(g,'gate'),patch.object(g,'stamp'), \
             patch.object(g.s,'_frame',side_effect=lambda obs:str(obs).encode()):
            folder=Path(temp)
            items=g.pair_run(model,cfg,42,(20,21),folder,"one")
            a=items[0]["arms"]
            self.assertEqual([a[n]['cut'] for n in 'ASML'],[None,25,35,25])
            self.assertEqual([a[n]['steps_sub'] for n in 'ASML'],[0,50,50,60])
            self.assertEqual((folder/'one/20/frames/5.png').read_bytes(),b'5')
            recovered=g.pair_run(None,cfg,42,(20,21),folder,"two")
            self.assertEqual(items,recovered)
            more=g.pair_run(model,cfg,42,(22,23),folder,"one")
            b=more[0]['arms']
            self.assertEqual(b['A'],b['S'])
            self.assertEqual(b['A'],b['L'])
            self.assertEqual(b['M']['cut'],40)
            self.assertIsNone(more[1]['arms']['M']['cut'])

    def test_permutation_and_round_robin(self):
        with TemporaryDirectory() as tmp,patch.object(watch,'OUT',Path(tmp)):
            for n in watch.ORDER:
                pairs=g.pairing(n,4200042)
                self.assertEqual(sorted(v for pair in pairs for v in pair),list(range(20,50)))
                self.assertEqual(watch.next_job({}),(n,0,1))
                g.s._atomic(Path(tmp)/'batches'/f't{n}-4200042'/'result.json',{})
            self.assertEqual(watch.next_job({}),(5,1,4))
            self.assertEqual(watch.next_job({5:1e12}),(45,1,4))
