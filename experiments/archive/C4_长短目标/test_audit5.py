"""只在临时目录用合成结果验证两目标分支的完成判据与同初态比较。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import queue5 as q
import audit5 as audit

class Tests(unittest.TestCase):
    def test_results(self):
        with tempfile.TemporaryDirectory() as d,patch.object(q,'R',Path(d)):
            self.assertIsInstance(audit.audit('5S'),str)
            for g,a in q.TRAIN:
                p=q.out(g,a)
                (p/'checkpoints/buffers').mkdir(parents=True)
                w=a=='W'
                actor=a in ('E','M')
                ident=dict(arm=a,goal=g,seed=101,warmup_sha256='example')
                q.atomic(p/'pilot.json',ident)
                q.atomic(p/('warmup.complete.json' if w else 'u260.complete.json'),
                         dict(identity=ident,updates=0 if w else 260,step=100,host_sha256='example'))
                q.atomic(p/'training-summary.json',dict(updates=260,eligible_steps=10493,completed_episodes=68,
                         filter_skipped_updates=1,used_main_windows=16900*actor,used_aux_windows=0,budget_cut_steps=0,
                         optimizer_updates=dict(critic=5200,temperature=260,actor=260*actor,editor=260),
                         draw_counts=dict(demo_bc_used=16900*actor,online_bc_used=0)))
                for i in range(101,106):
                    (p/'checkpoints/buffers'/f'{i:012d}.pkl').write_bytes(b'synthetic')
                for name in (['p-repeat-check'] if w else ['dev-65','dev-130']):
                    q.atomic(p/(name+'.json'),dict(all_identical=True))
                names=['evaluation','sft-evaluation'] if w else ['evaluation','equal-budget','vla-evaluation']
                if a=='M':names.append('swap-evaluation')
                if actor:names.append('cross-evaluation')
                for name in names:
                    target=({'5S':'5L','5L':'5S'}[g] if name=='cross-evaluation' else g)
                    n=1 if a=='M' else 0
                    rows=[dict(init_id=i,success=i<35+n,first_stage_steps={'in':110},
                               final_stages={'in':i<35+n,'close':i<35+n}) for i in range(20,50)]
                    q.atomic(p/(name+'.json'),dict(goal=target,arm=a,seed=7042,teacher_calls=0,split='test',
                        sft_only=name.split('-')[0] in ('vla','sft','cross'),tasks={'libero90_task_5':dict(trials=rows)}))
            for g,a in q.PIPE:self.assertTrue(q.complete(g,a))
            for g in q.GOALS:
                result=audit.audit(g)
                self.assertEqual(result['同初态配对']['M 相对 E']['救回'],[35])
                self.assertIn('提醒',result)
                self.assertTrue(result['预热后前五步回放文件逐字节一致'])
            p=q.out('5S','E')/'training-summary.json'
            s=q.read(p)
            s['optimizer_updates']['actor']=259
            q.atomic(p,s)
            with self.assertRaises(ValueError):audit.audit('5S')

if __name__=='__main__':unittest.main()
