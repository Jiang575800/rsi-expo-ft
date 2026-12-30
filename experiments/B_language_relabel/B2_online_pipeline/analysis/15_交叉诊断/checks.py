"""离线验证实际 622 来源和组合装配。模拟环境复用原始记录测试文件协议，不产生交叉组实测结论。"""
from swap_proof import *
from types import SimpleNamespace as NS
from unittest.mock import patch,MagicMock
import io,contextlib,ast,unittest,tempfile,copy,random,shutil
import swap_proof as proof
import lease,deploy
from deploy import LOCAL,BUNDLE,DEMO
def save(p,item):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(pack(item))
class Model:
    def __init__(self,hashes):
        self.hashes=hashes
        self.actor_train_state=NS(step=0,vla=hashes['vla'])
        self.cached=None
    def replace(self,actor_train_state,_infer_cache):
        assert _infer_cache is None
        return Model(dict(self.hashes,vla=actor_train_state.vla))
    def cache_infer_params(self):
        self.cached=copy.deepcopy(self.hashes)
        return self
def fingerprint(m):
    assert m.hashes==m.cached
    return m.hashes
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys=read(BUNDLE/'keys.json')
        cls.meta,cls.table=reference(DEMO,cls.keys)
        cls.hashes=expected(cls.meta)
        cls.token=digest(BUNDLE/'manifest.json')
    def test_bundle(self):
        b=deploy.artifact()
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            assert z.testzip() is None and len(z.namelist())==11
            assert z.read('swap_proof.py')==(LOCAL/'swap_proof.py').read_bytes()
            assert z.read('lease.py')==(LOCAL/'lease.py').read_bytes()
            assert 'ask(' not in z.read('cycle.py').decode()
            assert 'proc.insert_transition' not in z.read('cycle.py').decode()
            assert 'DEADLINE:' not in z.read('cycle.py').decode()
            assert 'validation.run(a, proc, task, protocol)' in z.read('run1.py').decode()
            assert 'SEED==622' in z.read('run1.py').decode()
            assert 'physical' not in z.namelist()
        with self.assertRaises(AssertionError):deploy.request('start',3)
        with self.assertRaises(AssertionError):deploy.request('next',0)
    def test_layouts(self):
        assert [len(schedule(i)) for i in (0,2,1)]==[52,40,28]
        assert SHARDS[0]+SHARDS[2]+SHARDS[1]==random.Random(6221229).sample(range(20,50),30)
        all_rows=[]
        for idx in PREV:
            items=schedule(idx)
            assert sorted(items)==sorted([(s,i,m) for s,i in KEYS if i in SHARDS[idx] for m in MIXES])
            assert all(x[0]==SEEDS[0] for x in items[:len(items)//2])
            assert all(items[n][:2]==items[n+1][:2] and items[n][2]!=items[n+1][2] for n in range(0,len(items),2))
            all_rows+=items
        assert len(all_rows)==len(set(all_rows))==120
    def test_real_source(self):
        assert len(self.table)==60
        assert {k:sum(x[k] for x in self.table.values()) for k in BASELINES}==BASELINES
        assert short_signature(self.hashes)['V0N0']==read(DEMO/'checked.json')['initial']
        assert len(set(short_signature(self.hashes).values()))==4
        for n in ('V0N0','V64N64'):
            assert sum(len(v) for v in self.hashes[n].values())==195
    def test_interchange(self):
        models=combine(Model(self.hashes['V0N0']),Model(self.hashes['V64N64']))
        assert all(fingerprint(m)==self.hashes[k] for k,m in models.items())
        models['V0N64'].cached['vla']={}
        with self.assertRaises(AssertionError):fingerprint(models['V0N64'])
        p=dict(self.meta['protocol'],external_agents=False,evaluation_only=True,update_budget=0,hindsight=False)
        same_model(p,self.hashes['V0N0'],self.meta)
        with self.assertRaises(AssertionError):same_model(p,self.hashes['V64N0'],self.meta)
        with self.assertRaises(AssertionError):same_model(dict(p,seed=621),self.hashes['V0N0'],self.meta)
    def test_refusal(self):
        with zipfile.ZipFile(DEMO/'verified.zip') as z:
            d=json.loads(z.read('before-expo-812701-20.json'))
        for mutate in (lambda r:r.update(start='x'),lambda r:r.update(decisions=[1]),lambda r:r['blocks'][0].update(key=[1,2]),
                       lambda r:r['blocks'][0].update(scores=[3.]),lambda r:r.update(version=64),lambda r:r['rows'][0].update(cmd='PUT')):
            item=copy.deepcopy(d);mutate(item)
            with self.assertRaises(AssertionError):verify_episode(item,'expo',812701,20,0,self.keys,self.table[812701,20])
    def test_q_archive(self):
        # 复用已归档的真实 621 D 对照作相同接口检验，仅在测试内替换限定来源。
        f=LOCAL.parent/'qstudy/runs/q621d'
        with zipfile.ZipFile(f/'verified.zip') as z:
            s=json.loads(z.read('spec.json'));r=json.loads(z.read('result.json'))
        code=ast.get_source_segment((LOCAL/'lease.py').read_text(),next(n for n in ast.parse((LOCAL/'lease.py').read_text()).body if getattr(n,'name','')=='validate_q'))
        ns=dict(vars(lease),ARCHIVE=r['source_archive'],WEIGHTS=r['source_weights'])
        exec(code.replace("r['seed']==622","r['seed']==621"),ns)
        assert ns['validate_q'](f,s)==read(f/'checked.json')['archive']
        with self.assertRaises(AssertionError):lease.validate_q(f,s)
    def test_handoff(self):
        with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
            base=Path(tmp);here=base/'swap';old=base/'qstudy';online=base/'online';same=base/'same';runtime=base/'runtime'
            shutil.copytree(BUNDLE,here)
            for p,folder in [(LOCAL.parent/'qstudy/bundle/manifest.json',old),(LOCAL.parent/'same621/bundle/manifest.json',same),
                             (LOCAL.parent/'demo/bundle/manifest.json',online),(LOCAL.parent/'demo/bundle/manifest.json',online/'dyn622on')]:
                folder.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(p,folder/'manifest.json')
            (runtime/'env/bin').mkdir(parents=True)
            (runtime/'assets.ready').touch();(runtime/'env/bin/python').touch()
            save(online/'dyn622on/done.json',dict(archive=ARCHIVE,weights=WEIGHTS))
            p=old/'q622d'
            spec=dict(name='q622d',seed=622,source='dyn622on',arm='D',started=2,manifest=Q_HASH,job=JOB,team=TEAM,gpu=0,uuid='dev0')
            save(p/'spec.json',spec)
            (p/'run1.pid').write_text('2147483647')
            (online/'gpu0.lock').touch()
            device=['0','dev0','9','0','0']
            fake=NS(check_output=MagicMock(return_value=b''),Popen=MagicMock(return_value=NS(pid=2147483645)),DEVNULL=-3,STDOUT=-2)
            opts=dict(__file__=str(here/'lease.py'),HERE=here,B=runtime,ONLINE=online,QROOT=old,SAME=same,SRC=online/'dyn622on',
                      stopped=lambda *a:'',sp=fake,gpu=lambda:[device]*3,validate_q=lambda *a:'archive')
            with patch.dict(vars(lease),**opts):
                start=lambda:lease.start(0,self.token)
                with self.assertRaises(AssertionError):start()
                save(p/'done.json',{})
                with (online/'gpu0.lock').open('r+b') as fp:
                    lease.fcntl.flock(fp,lease.fcntl.LOCK_EX|lease.fcntl.LOCK_NB)
                    with self.assertRaises(BlockingIOError):start()
                with patch.object(lease,'live',lambda p:True):
                    with self.assertRaises(AssertionError):start()
                with patch.object(lease,'validate_q',side_effect=AssertionError):
                    with self.assertRaises(AssertionError):start()
                device[2]='2001'
                with self.assertRaises(AssertionError):start()
                device[2]='7';fake.check_output.return_value=b'1243'
                with self.assertRaises(AssertionError):start()
                fake.check_output.return_value=b''
                fake.Popen.assert_not_called()
                assert start()['spec']['gpu']==0 and start()['spec']['previous']['name']=='q622d'
                assert fake.Popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES']=='0'
                assert len(fake.Popen.call_args.kwargs['pass_fds'])==2
                fake.Popen.assert_called_once()
    def test_stop(self):
        with patch.object(proof.time,'time',lambda:END-60):
            assert stopped(0,70) and not stopped(0,35)
        with patch.object(proof.time,'time',lambda:END-30):
            assert stopped(1,35)
    def fixture(self,idx,root,stop=None):
        D=root/name(idx)
        D.mkdir()
        for n in ('manifest.json','keys.json','plan.json'):shutil.copyfile(BUNDLE/n,D/n)
        s=dict(gpu=idx,job=JOB,team=TEAM,name=name(idx),evaluation_only=True,seed=622,deadline=END,source=SRC.name,
               source_archive=ARCHIVE,source_weights=WEIGHTS,manifest=self.token,layouts=SHARDS[idx],action_seeds=list(SEEDS),
               previous=dict(name=PREV[idx],archive='test',exited=[PREV[idx]]))
        if (LOCAL.parent/'qstudy/runs'/PREV[idx]/'checked.json').exists():
            s['previous']['archive']=read(LOCAL.parent/'qstudy/runs'/PREV[idx]/'checked.json')['archive']
        p=dict(self.meta['protocol'],gpu=idx,spec=s,external_agents=False,evaluation_only=True,update_budget=0,hindsight=False)
        save(D/'spec.json',s);save(D/'run1-init.json',p);save(D/'egl.json',{})
        n=0
        def finished(index,margin):return '模拟截止' if stop is not None and n>=stop else ''
        with zipfile.ZipFile(DEMO/'verified.zip') as z:
            def episode(model,task,i,e,mode,seed,proc):
                nonlocal n
                assert proc is None and mode=='expo' and e==0
                mix=next(k for k in MIXES if fingerprint(model)==self.hashes[k])
                assert schedule(idx)[n]==(seed,i,mix)
                n+=1
                phase='before' if mix=='V0N64' else 'after'
                d=json.loads(z.read(f'{phase}-expo-{seed}-{i}.json'))
                d['version']=0
                return d,None
            mods=dict(run1=NS(D=D,spec=s,write=save),cycle=NS(episode=episode),optimize=NS(fingerprints=fingerprint),
                      swap_restore=NS(restore=lambda *args:Model(self.hashes['V64N64']).cache_infer_params()))
            with patch.dict(sys.modules,**mods),patch.multiple(proof,HERE=root,SRC=DEMO,stopped=finished),contextlib.redirect_stdout(io.StringIO()):
                proof.run(Model(self.hashes['V0N0']),NS(replay_buffer=range(6475)),None,p)
        with patch.object(deploy,'OUT',root):
            return deploy.verify(idx,(self.meta,self.table))
    def test_partial(self):
        with tempfile.TemporaryDirectory(dir=LOCAL) as d:
            folder=Path(d)
            r=self.fixture(0,folder,3)
            assert r['pairs']==1 and not r['complete'] and r['tests']==3
            with patch.object(deploy,'OUT',folder):report=deploy.compare()
            assert not report['complete'] and len(report['unpaired'])==1 and len(report['missing'])==59
            assert report['paired_only']['pairs']==1
    def test_full(self):
        with tempfile.TemporaryDirectory(dir=LOCAL) as d:
            folder=Path(d)
            for idx in PREV:
                r=self.fixture(idx,folder)
                assert r['pairs']==len(SHARDS[idx])*2 and r['complete']
            with patch.object(deploy,'OUT',folder):report=deploy.compare()
            assert report['complete'] and not report['missing'] and not report['unpaired']
            assert report['paired_only']['wins']==dict(V0N0=36,V64N64=2,V0N64=36,V64N0=2)
            assert report['paired_only']['pairs']==60 and report['paired_only']['layouts']==30
if __name__=='__main__':unittest.main(verbosity=2)
