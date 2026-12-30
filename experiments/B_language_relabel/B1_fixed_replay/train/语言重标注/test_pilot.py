"""使用真实动作序列及替代观测测试时间对齐。不会执行物理仿真或模型推理。"""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import audit as a
import pilot as p
import compare


class Recorded:
    def __init__(self, record, drift=None):
        self.d = record
        self.drift = drift
        self.image = np.zeros((256, 256, 3), np.uint8)

    def reset(self, init_id):
        if init_id != self.d['init']:
            raise ValueError
        self.t = 0
        return self.obs()

    def obs(self):
        self.image.fill(self.t)
        return dict(image=self.image, wrist_image=self.image, state=np.full(8, self.t, np.float32))

    def step(self, x):
        np.testing.assert_array_equal(x, np.asarray(self.d['rows'][self.t]['action'], np.float32))
        self.t += 1
        return self.obs(), 0, self.t == self.d['step'], False

    def fingerprint(self, obs):
        if self.drift == self.t:
            return 'bad'
        return self.d['rows'][self.t-1]['state'] if self.t else self.d['start']

    def read(self, obs):
        return self.d['rows'][self.t-1]

    def close(self):
        pass


MOCK = SimpleNamespace(Sensors=lambda env:env, fingerprint=Recorded.fingerprint)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs, cls.items = p.primary()
        cls.d = cls.runs[342, 8, 'A']

    def test_receipts(self):
        s, episodes, rows = a.audit(self.runs)
        self.assertEqual((len(episodes), len(rows)), (31,155))
        self.assertEqual(s['主令分类'], {'按序成功':13, '失败局仅关屉':4, '未关屉就放碗':10,
                                         '截尾隔离':3, '顺序冲突或重开':1})
        self.assertEqual(s['教师实际切令'], 4)
        self.assertEqual((s['关稳后首次接触中位步数'], s['关稳后50步内触碗局数']), (61, 2))
        self.assertEqual(len(s['首轮初态']), 10)

    def test_isolation(self):
        for k, v in [('init', 20), ('init', 14), ('stage','pilot'), ('arm','C')]:
            with self.assertRaises(ValueError):
                a.windows({**self.d, k:v})
        for k in [(342,2,'A'),(442,1,'A'),(342,10,'A')]:
            self.assertFalse(a.windows(self.runs[k]))
        self.assertEqual({w['类别'] for w in a.windows(self.runs[342,7,'A'])}, {'失败关屉'})

    def test_windows(self):
        for d in self.runs.values():
            if d['arm'] != 'A':
                continue
            seen = set()
            for w in a.windows(d):
                t = w['已执行步']
                self.assertLessEqual(t+10, d['step'])
                self.assertEqual(w['起点指纹'], d['rows'][t-1]['state'])
                self.assertFalse(seen.intersection(range(t, t+10)))
                seen.update(range(t, t+10))
                if w['类别'] == '切换放碗':
                    self.assertTrue(all(v['closed'] for v in d['rows'][t-5:t+10]))
                    self.assertTrue(d['success'])

    def test_pre_action(self):
        total = 0
        for d in self.runs.values():
            if d['arm'] == 'A' and d['success']:
                samples = p.replay_one(d, lambda:Recorded(d), MOCK)
                total += len(samples)
                for i, x in enumerate(samples):
                    t = a.stable(d['rows'])+10*i
                    self.assertTrue((x['state'] == t).all() and (x['image'] == t).all())
                    np.testing.assert_array_equal(x['actions'], np.array(
                        [v['action'] for v in d['rows'][t:t+10]], np.float32))
        self.assertEqual(total, 65)

    def test_drift_stops(self):
        for t in (0, 30, self.d['step']):
            with self.assertRaises(ValueError):
                p.replay_one(self.d, lambda:Recorded(self.d,t), MOCK)

    def test_verified_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache'
            selected = [d for d in self.runs.values() if d['arm'] == 'A' and d['success']]
            it = iter(selected)
            p.make_cache(path, lambda:Recorded(next(it)), MOCK)
            data, _ = p.read_cache(path)
            self.assertEqual(data['actions'].shape, (65,10,7))
            self.assertEqual(data['image'].shape, (65,256,256,3))
            with (path / 'data.npz').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                p.read_cache(path)

    def test_incomplete_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p.write_json(root / 'config.json', dict(arm='base',eval_seeds=p.EVAL))
            with self.assertRaises(FileNotFoundError):
                compare.collect(root, 'base', None)

    def test_sampling(self):
        for seed in p.TRAIN:
            pairs, demo = p.schedule(seed)
            np.testing.assert_array_equal(np.bincount(pairs.flatten()), np.full(65,2))
            self.assertEqual(demo.shape,(65,6))
            self.assertTrue(all(len(set(v)) == 6 for v in demo))
            self.assertTrue(all(len(set(v)) == 2 for v in pairs))
            data = dict(actions=np.arange(65*70).reshape(65,10,7),state=np.arange(65*8).reshape(65,8))
            for ids in pairs:
                (x,wx),(y,wy),(z,wz) = [p.aux_batch(data,ids,m) for m in ('main','replay','relabel')]
                self.assertEqual((wx,wy,wz),(0.,.25,.25))
                for u,v,w in zip(x,y,z):
                    self.assertEqual((u['prompt'],v['prompt'],w['prompt']),(a.MAIN,a.MAIN,a.PUT))
                    for k in data:
                        np.testing.assert_equal(u[k],v[k])
                        np.testing.assert_equal(v[k],w[k])

    def test_pairing(self):
        x = {(i,j):dict(start=i,first_keys=[j],success=i==20) for i in range(20,50) for j in p.EVAL}
        y = {k:{**d,'success':False} for k,d in x.items()}
        result = compare.stats([compare.paired(x,y)])
        self.assertEqual((result['净增百分点'],result['救回'],result['损失']),(3.33,5,0))
        y[20,p.EVAL[0]]['start'] = 99
        with self.assertRaises(ValueError):
            compare.paired(x,y)


if __name__ == '__main__':
    unittest.main()
