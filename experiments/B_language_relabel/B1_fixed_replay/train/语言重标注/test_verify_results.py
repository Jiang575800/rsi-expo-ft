"""合成回执用于检查拒绝异常和配对逻辑，不产生实验成绩。"""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit
import compare
import pilot
import verify_results as v

CACHE_SHA = 'a'*64


def example(init=20, seed=pilot.EVAL[0], n=9, success=True):
    rows = [dict(step=t, state='b'*64, action=[0.]*7, prompt=audit.MAIN,
                 closed=True, placed=success and t == n, contact=t == 7)
            for t in range(1, n+1)]
    return dict(init=init, seed=seed, rows=rows, start='c'*64, step=n,
                first_keys=[[seed,init*100+j] for j in range((n+4)//5)],
                success=success, stable=5, contact=7, placed_open=False)


def config(arm, seed):
    d = dict(checkpoint=v.CHECKPOINT, pilot=pilot.digest(Path(pilot.__file__)),
             sources={str(k):s for k,s in audit.DIGEST.items()}, arm=arm,
             train_seed=seed, eval_seeds=list(pilot.EVAL))
    if arm != 'base':
        aux, ids = pilot.schedule(seed)
        d.update(steps=pilot.STEPS, lr=pilot.LR, aux=aux.tolist(), demos=[[int(i),0] for i in ids.flat],
                 label=pilot.ARMS[arm][0], weight=pilot.ARMS[arm][1], cache=CACHE_SHA, demo_sha=v.DEMO)
    return d


def fake_json(path):
    group = path.parent.name.split('-')
    arm = group[0]
    seed = int(group[1]) if len(group) == 2 else None
    if path.name == 'config.json':
        return config(arm, seed)
    if path.name == 'complete.json':
        return dict(episodes=len(pilot.EVAL)*30, updates=0 if arm == 'base' else pilot.STEPS)
    s, init = map(int, path.stem.split('-'))
    if init == 20 and arm == 'replay':
        return example(init,s,250,False)
    return example(init,s)


class Verification(unittest.TestCase):
    def test_episode(self):
        for d in (example(), example(n=250), example(n=250,success=False)):
            v.verify_episode(d,20,pilot.EVAL[0])
        for key, value in [('contact',8),('stable',0),('placed_open',True),('first_keys',[[1,2]]),
                           ('first_keys',[[1,2],[1,2]]),('start','')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.verify_episode({**example(),key:value},20,pilot.EVAL[0])
        with self.assertRaises(ValueError):
            v.verify_episode(example(n=249,success=False),20,pilot.EVAL[0])

    def test_rows(self):
        for key, bad in [('placed',True),('step',4),('action',[0]*6),('action',[float('nan')]*7),
                         ('state',''),('prompt',audit.PUT),('closed',1)]:
            d = example()
            d['rows'][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.verify_episode(d,20,pilot.EVAL[0])

    def test_training_plan(self):
        seed = pilot.TRAIN[0]
        for arm in pilot.ARMS:
            d = config(arm,seed)
            v.verify_config(d,arm,seed,CACHE_SHA)
            for key, bad in [('checkpoint',''),('cache',''),('demo_sha',''),('steps',1),('aux',[]),
                             ('weight',4.),('lr',0.),('sources',{}),('demos',d['demos'][:-1])]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    v.verify_config({**d,key:bad},arm,seed,CACHE_SHA)

    def test_metrics(self):
        rows = [dict(actor_state_step=i, actor_lr=pilot.LR, actor_main_loss=.4, actor_sub_loss=.4,
                     actor_loss=.5, actor_grad_norm=.1, actor_param_norm=10.) for i in range(pilot.STEPS)]
        path = SimpleNamespace(read_text=lambda:'\n'.join(map(json.dumps,rows)))
        self.assertEqual(v.verify_losses(path,.25)['更新次数'],65)
        with self.assertRaises(ValueError):
            v.verify_losses(path,0)
        for key, bad in [('actor_state_step',42),('actor_main_loss',float('nan')),('actor_lr',0.)]:
            old = rows[4][key]
            rows[4][key] = bad
            with self.assertRaises(ValueError):
                v.verify_losses(path,.25)
            rows[4][key] = old
        rows.pop()
        with self.assertRaises(ValueError):
            v.verify_losses(path,.25)

    @patch.object(v,'LORA_COUNT',1)
    @patch.object(v,'LORA_SIZE',2)
    def test_weights(self):
        for k,x,ok in [('p/lora',np.ones(2,np.float32),True), ('p/kernel',np.ones(2,np.float32),False),
                       ('p/lora',np.zeros(1,np.float32),False),('p/lora',np.zeros(2,np.float64),False),
                       ('p/lora',np.array([1,np.nan],np.float32),False)]:
            f = BytesIO()
            np.savez(f, **{k:x})
            f.seek(0)
            if ok:
                self.assertTrue(v.valid_digest(v.verify_lora(f)))
            else:
                with self.assertRaises(ValueError):
                    v.verify_lora(f)

    def test_real_actions(self):
        runs, rows = pilot.primary()
        data = dict(image=np.broadcast_to(np.uint8(0),(65,256,256,3)),state=np.zeros((65,8)))
        data['wrist_image'] = data['image']
        data['actions'] = np.array([[a['action'] for a in runs[w['种子'],w['初态'],'A']['rows'][
            w['已执行步']:w['已执行步']+10]] for w in rows],np.float32)
        with patch.object(pilot,'read_cache',return_value=(data,CACHE_SHA)):
            self.assertEqual(v.verify_cache(Path('.')),CACHE_SHA)
            data['actions'][0,0,0] += 1.
            with self.assertRaises(ValueError):
                v.verify_cache(Path('.'))

    @patch.object(v,'verify_cache',return_value=CACHE_SHA)
    @patch.object(v,'verify_losses',side_effect=lambda path,weight:{})
    @patch.object(v,'verify_lora',return_value='e'*64)
    def test_compare(self, *unused):
        root = Path('.')
        for quick in (True,False):
            seeds = pilot.TRAIN[:1] if quick else pilot.TRAIN
            seen = set()
            def read(path):
                seen.add(path.parent.name)
                return fake_json(path)
            with patch.object(compare,'read',side_effect=read):
                got = v.verify(root,quick)
                self.assertEqual(seen,{'base'}|{f'{arm}-{s}' for arm in pilot.ARMS for s in seeds})
                self.assertEqual(got['评测局数'],600 if quick else 1500)
                expected = compare.compare(root,seeds)
                for k in ('逐对比','逐训练种子'):
                    self.assertEqual(got[k],expected[k])
                json.dumps(got,ensure_ascii=False,allow_nan=False)

    @patch.object(v,'verify_cache',return_value=CACHE_SHA)
    @patch.object(v,'verify_losses',side_effect=lambda path,weight:{})
    @patch.object(v,'verify_lora',return_value='e'*64)
    def test_mismatch(self, *unused):
        for change in ('start','key','demo'):
            def altered(path):
                d = fake_json(path)
                if path.parent.name == 'relabel-621':
                    if change == 'start' and 'start' in d:
                        d['start'] = 'f'*64
                    if change == 'key' and 'first_keys' in d:
                        d['first_keys'][1][0] += 1
                    if change == 'demo' and 'demos' in d:
                        d['demos'][0][1] += 1
                return d
            with patch.object(compare,'read',side_effect=altered), self.assertRaises(ValueError):
                v.verify(Path('.'),True)


if __name__ == '__main__':
    unittest.main()
