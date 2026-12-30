"""离线单元测试与真实历史轨迹回读。测试不使用 GPU、云端或教师。"""
import tempfile,unittest,copy,io,ast
from unittest.mock import patch
from contextlib import ExitStack
from proof import *
import deploy,build,lease
LOCAL=Path(__file__).resolve().parent
RUN=LOCAL.parent/'demo'
W1=Path(__file__).resolve().parents[2]/'history/任务1每10步动态引导-20261229/回执/hr1229on'
class Checks(unittest.TestCase):
    def test_build(self):
        sha1=build.generate()
        assert sha1==digest(LOCAL/'bundle/manifest.json')
        b=deploy.artifact()
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            assert z.testzip() is None and len(z.namelist())==9
            assert sha(z.read('plan.json'))==PLAN
            cycle=z.read('cycle.py').decode()
            assert all(x not in cycle for x in ('ask(','proc.insert_transition','agent.update','learner.fit'))
            assert "jax.random.fold_in(base.initial_key(seed, i), t)" in cycle
            r=z.read('run1.py').decode()
            assert 'return validation.run(a, proc, task, protocol)' in r and 'SEED==621' in r
            assert 'return cycle.run' not in r and 'waitfile' in r
            assert 'external_agents=False, evaluation_only=True' in r
            original=(RUN/'bundle/run1.py').read_text()
            for text in (r,original):ast.parse(text)
            assert original[original.index('    args = ['):original.index('    sys.argv =')]==r[r.index('    args = ['):r.index('    sys.argv =')]
    def test_callback(self):
        import types,proof
        source=(LOCAL/'bundle/run1.py').read_text()
        callback=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='body')
        NS=types.SimpleNamespace
        class Buffer:
            _v4_demo_count=6475
            def __len__(self):return self._v4_demo_count
        model=NS(n_edit_samples=8,N=8)
        task=NS(demo_sha256='demo')
        proc=NS(replay_buffer=Buffer())
        spec=dict(gpu=2,seed=621)
        original=read(RUN/'assets-status.json')['proof']
        capture=[]
        scope=dict(u=NS(WEIGHTS=BASE,MANIFEST='m',SOURCES={}),task=task,proof=original,spec=spec,run='run1',SEED=621,
                   pins={},args=[],D=LOCAL/'bundle',sha=digest,time=time,print=lambda *a,**k:None,write=lambda f,x:capture.append((f,x)),waitfile=lambda f:None)
        exec(compile(ast.Module(body=[callback],type_ignores=[]),'<body>','exec'),scope)
        with patch.object(proof,'run',side_effect=lambda a,p,t,m:m) as entry:
            report=scope['body'](None,None,model,proc,None,None,None,0)
            entry.assert_called_once_with(model,proc,task,report)
        assert report['reconstruction']==original and report['spec']==spec and report['plan']==PLAN
        assert not report['external_agents'] and not report['hindsight'] and report['evaluation_only'] and report['update_budget']==0
        assert capture==[(scope['D']/'run1-init.json',report)]
    def test_history(self):
        # 这里只检查轨迹校验器，历史分组不记为 BSA 的新结果。
        scores={'vla':0,'expo':0}
        with zipfile.ZipFile(W1/'verified.zip') as z:
            for mode,key,i in KEYS:
                b=read(RUN/'prior621'/f'before-{mode}-{key}-{i}.json')
                a=json.loads(z.read(f'after-{mode}-{key}-{i}.json'))
                scores[mode]+=score(b,a)
        self.assertEqual(scores,dict(vla=32,expo=25))
        assert len(KEYS)==120 and len(set(KEYS))==120
        for bad in ({'start':'x'},{'version':64},{'decisions':[True]},{'seed':812703}):
            self.assertRaises(AssertionError,score,{**b,**bad},a)
        bad=copy.deepcopy(b);bad['blocks'][0]['key']=[100,90]
        self.assertRaises(AssertionError,score,bad,a)
    def test_initial_identity(self):
        with zipfile.ZipFile(W1/'verified.zip') as z:marks=json.loads(z.read('result.json'))['marks']
        s=read(RUN/'prior621/run1-init.json')
        s.update(spec=dict(job=JOB,team=TEAM,name='dyn621on',manifest=ORIGINAL),seed=621,reconstruction=read(RUN/'assets-status.json')['proof'])
        p=dict(s,external_agents=False,evaluation_only=True,update_budget=0)
        initial=marks[0]['params']
        meta=dict(protocol=s,marks=marks)
        self.assertEqual(same_model(p,initial,meta),sha(pack(initial)))
        self.assertRaises(AssertionError,same_model,{**p,'seed':622},initial,meta)
        self.assertRaises(AssertionError,same_model,{**p,'args':p['args']+['--seed=622']},initial,meta)
        changed=copy.deepcopy(initial);g=changed['target'];g[next(iter(g))]='bad'
        self.assertRaises(AssertionError,same_model,p,changed,meta)
    def test_deadline(self):
        with patch('lease.time.time',return_value=END-3000):
            self.assertRaises(AssertionError,lease.budget)
        with patch('proof.time.time',return_value=END-49):
            self.assertRaises(InterruptedError,guard)
    def test_slot(self):
        with ExitStack() as stack:
            tmp=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=LOCAL)))
            cards=tmp/'online'; cards.mkdir()
            stack.enter_context(patch.multiple(lease,ONLINE=cards,QROOT=tmp/'qstudy',HERE=tmp,R=tmp/'same',SRC=cards/'dyn621on'))
            stack.enter_context(patch.object(lease,'verify_archive',return_value=({'archive':'a'},{})))
            proc=stack.enter_context(patch.object(lease.sp,'check_output',return_value=b''))
            dev=['1','GPU-abc','0','0','0001']
            spec=dict(job=JOB,team=TEAM,uuid=dev[1],manifest=ORIGINAL,gpu=1,started=2)
            prev=cards/'dyn621off';prev.mkdir()
            (prev/'spec.json').write_bytes(pack(spec))
            (prev/'done.json').write_bytes(pack({}))
            (prev/'run1.pid').write_text('99999999')
            self.assertRaises(AssertionError,lease.validate_slot,1,dev)
            (cards/'dyn622off').mkdir();(cards/'dyn622off/run1.pid').write_text('99999998')
            self.assertRaises(AssertionError,lease.validate_slot,1,dev)
            (prev/'NEXT').touch()
            self.assertEqual(lease.validate_slot(1,dev)['online'],'dyn621off')
            self.assertRaises(AssertionError,lease.validate_slot,1,[*dev[:2],'1024',*dev[3:]])
            proc.return_value=b'1337'
            self.assertRaises(AssertionError,lease.validate_slot,1,dev)
            proc.return_value=b''
            with patch.object(lease,'dead',side_effect=AssertionError('进程未结束')):
                self.assertRaises(AssertionError,lease.validate_slot,1,dev)
            (prev/'STOP').touch()
            with patch.object(lease,'verify_archive',side_effect=AssertionError('摘要错误')):
                self.assertRaises(AssertionError,lease.validate_slot,1,dev)
    def test_bad_args_fail_before_cli(self):
        with patch.object(deploy.wire,'query',side_effect=RuntimeError('拒绝发起 CLI')):
            for arg in ('3','-1','dyn621on','0,1',''):
                self.assertRaises(AssertionError,deploy.request,'start',arg)
            self.assertRaises(AssertionError,deploy.request,'start')
            self.assertRaises(AssertionError,deploy.request,'status','0')
            self.assertRaises(AssertionError,deploy.request,'stop')
    def test_replay_actor(self):
        # 用历史轨迹替身模拟主循环，确认只有声明的 120 局与 U0，归档后不改变真实材料。
        import types,proof
        with ExitStack() as stack:
            root=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=LOCAL)))
            out=root/NAME;out.mkdir()
            saved=stack.enter_context(zipfile.ZipFile(W1/'verified.zip'))
            marks=json.loads(saved.read('result.json'))['marks']
            s=read(RUN/'prior621/run1-init.json')
            s.update(spec=dict(job=JOB,team=TEAM,name='dyn621on',manifest=ORIGINAL),seed=621,reconstruction=read(RUN/'assets-status.json')['proof'])
            p=dict(s,external_agents=False,evaluation_only=True,update_budget=0)
            meta=dict(protocol=s,marks=marks)
            spec=dict(seed=621,name=NAME,source='dyn621on',source_archive='unit',manifest='test')
            def write(f,o):
                assert f.parent==out and not f.exists()
                f.write_bytes(pack(o))
            def episode(a,t,i,e,mode,key,proc):
                assert e==0 and proc is None and (mode,key,i) in KEYS
                return read(RUN/'prior621'/f'before-{mode}-{key}-{i}.json'),[]
            metrics={(m['mode'],m['seed'],m['i']):m for m in read(RUN/'prior621/before.json')}
            run=types.SimpleNamespace(D=out,spec=spec,write=write)
            cycle=types.SimpleNamespace(episode=episode,metrics=lambda d:metrics[d['mode'],d['seed'],d['i']])
            opt=types.SimpleNamespace(fingerprints=lambda a:marks[0]['params'])
            stack.enter_context(patch.dict(sys.modules,{'run1':run,'cycle':cycle,'optimize':opt}))
            stack.enter_context(patch.multiple(proof,HERE=root,SRC=W1,guard=lambda:None,verify_archive=lambda p:({'archive':'unit'},meta)))
            for f in ['spec.json','manifest.json','plan.json','run1-init.json','egl.json']:write(out/f,{})
            actor=types.SimpleNamespace(actor_train_state=types.SimpleNamespace(step=0))
            actor.cache_infer_params=lambda:actor
            stack.enter_context(patch('builtins.print'))
            proof.run(actor,types.SimpleNamespace(replay_buffer=range(6475)),None,p)
            report=read(out/'done.json')
            self.assertEqual(report['score'],dict(expo=25,vla=32))
            assert report['updates']==report['teacher_calls']==0 and report['tests']==120 and report['archive']==digest(out/'verified.zip')
if __name__=='__main__':unittest.main()
