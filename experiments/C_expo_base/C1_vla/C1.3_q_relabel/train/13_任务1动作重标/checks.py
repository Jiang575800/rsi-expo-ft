"""CPU 小模型、合成回放与原函数兼容性。无远端连接、无教师请求。"""
import localcpu,sys,types,ast,unittest,dataclasses,tempfile,copy
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace
import jax,jax.numpy as jnp,flax,flax.struct,optax
from flax import nnx
from flax.traverse_util import flatten_dict,unflatten_dict
from study import *
import deploy
HERE=Path(__file__).resolve().parent
sys.path.extend([str(HERE/'bundle'),str(HERE.parent/'demo')])
import success,dispatch,rules
def snippet(path,names):
    tree=ast.parse(path.read_text())
    code=ast.Module([f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names],type_ignores=[])
    assert len(code.body)==len(names)
    exec(compile(code,str(path),'exec'),globals())
import hashlib
snippet(HERE/'bundle/engine.py',{'compile_fit','make_bank','schedule','inputs','tree_hash','restore','save_npz'})
snippet(HERE/'bundle/optimize.py',{'tensors','hp','fingerprints'})
class Tiny(nnx.Module):
    def __init__(self):
        self.lora={f'p{i}':nnx.Param(jnp.array(.05)) for i in range(20)}
        self.base=nnx.BatchStat(jnp.array(2.))
    def compute_loss(self,key,obs,actions,train=True):
        assert train
        v=sum(x.value for x in self.lora.values())*self.base.value
        return ((v*actions-obs)**2).mean(axis=-1)
@flax.struct.dataclass
class State:
    params:object
    opt_state:object
    step:object
    tx:object=flax.struct.field(pytree_node=False)
    model_def:object=flax.struct.field(pytree_node=False)
    ema_decay:object=None
def fixture():
    model=Tiny()
    params=nnx.state(model)
    tx=optax.sgd(.01)
    state=State(params,tx.init(params.filter(nnx.Param)),jnp.array(0),tx,nnx.graphdef(model))
    shard=jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
    actor=NS(train_config=NS(ema_decay=None,trainable_filter=nnx.Param,lr_schedule=NS(create=lambda:lambda t:.01)),
             model_config=NS(paligemma_variant='gemma_lora',action_dim=32),train_state_sharding=shard,replicated_sharding=shard)
    return state,actor
def simulated():
    image=np.full((256,256,3),255,np.uint8)
    raw=[dict(image=image,wrist_image=image,state=np.full(8,i,np.float32)) for i in range(20)]
    rows=[dict(action=[i/20]*7,reward=int(i==19),step=i+1,closed=i>=9,placed=i==19,terminal=i==19,cmd='MAIN',state=sha(str(i).encode())) for i in range(20)]
    d=dict(e=1,i=1,n=20,seed=622,start=sha(b'init'),mode='train',success=True,version=0,rows=rows,origin=dict(closed=False,placed=False),
           decisions=[dict(threads=[12],t=10,choice='MAIN',active='MAIN')],blocks=[dict(cmd='MAIN',t=t) for t in range(0,20,5)])
    return d,raw
def fake_success():
    d,raw=simulated()
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        p=root/'train-01.json'
        p.write_bytes(pack(d))
        success.preserve_success(d,raw,p)
        data=(root/'qsuccess-01.npz').read_bytes()
    return d,getnp(data),data
def updates():
    return [dict(u=i+1,main=[i]*6,ids=['1-CLOSE','1-PUT'],prompts=['CLOSE','PUT'],aux_weight=.25) for i in range(64)]
def outcome(arm):
    rows=[dict(seed=s,mode=m,i=i,n=1,start=str(i),calls=0,version=64,e=0,keys=[[s,i]],success=arm=='D' and i==25)
          for m in ('expo','vla') for s in EVAL for i in IDS]
    return dict(seed=621,arm=arm,source_weights='a',source_archive='b',recipe_hash='c',plan_hash='d',bank_hash='e',optimizer_initial='h',updates=64,test=rows)
@dataclasses.dataclass
class Unit:
    params:object
    apply_fn:object=None
class Learner(NS):
    def replace(self,**kw):
        return Learner(**dict(vars(self),**kw))
    def cache_infer_params(self):
        return self.replace(_infer_cache=dict(actor_train_state=self.actor_train_state,edit_actor_params=self.edit_actor.params,
                          batch_encoder_params=self.batch_encoder.params,target_critic_params=self.target_critic.params))
def mock_model(offset):
    st,actor=fixture()
    st=st.replace(params=jax.tree.map(lambda x:x+offset,st.params))
    return Learner(actor_train_state=st,actor=actor,**{k:Unit({'w':jnp.array(1.+offset)}) for k in ('critic','target_critic','batch_encoder','edit_actor','temp','filter_critic')}).cache_infer_params()
class Checks(unittest.TestCase):
    def test_bundle(self):
        with zipfile.ZipFile(io.BytesIO(deploy.artifact())) as z:
            assert z.testzip() is None and sha(z.read('plan.json'))==PLAN
            entry=ast.parse(z.read('run1.py'))
            fn=next(x for x in ast.parse(z.read('engine.py')).body if getattr(x,'name','')=='run')
            call=next(x for x in ast.walk(entry) if isinstance(x,ast.Call) and ast.unparse(x.func)=='engine.run')
            assert len(fn.args.args)==len(call.args)==4 and 'ask(' not in z.read('cycle.py').decode()
            for n in ('study.py','engine.py','lease.py'):assert z.read(n)==(HERE/n).read_bytes()
        with self.assertRaises(AssertionError):deploy.args('q621on')
        with self.assertRaises(AssertionError):deploy.stat('start','621','U','3')
    def test_real_reader(self):
        d,a,b=fake_success()
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp).resolve()/'dyn621on'
            src.mkdir()
            write=lambda n,x:(src/n).write_bytes(pack(x))
            spec=dict(job=JOB,team=TEAM,manifest=ONLINE_HASH)
            (src/'manifest.json').write_bytes((HERE.parent/'demo/bundle/manifest.json').read_bytes())
            write('spec.json',spec)
            write('weights.npz',{})
            review=dict(id=1,threads=[1,2],source=sha(pack(d)),n=20,visible=[0,10,20],
                        events=[dict(label='CLOSE',start=0,evidence=10),dict(label='PUT',start=10,evidence=20)])
            audit=rules.audit(d,review,sha(pack(d)))
            assert len(audit['windows'])==2
            aux=io.BytesIO()
            np.savez(aux,ids=np.array(['1-CLOSE','1-PUT']),**{k:a[k][[0,2]] for k in ('image','wrist_image','state','actions')})
            proto=dict(hindsight=True,seed=621,checkpoint=SFT,weights=digest(src/'weights.npz'),samples=sha(aux.getvalue()),spec=spec,
                plan=PLAN,files={},expert_end=6475,update_budget=64,decision_interval=10)
            meta=dict(protocol=proto,marks=[dict(counters=dict(critic=1280,actor=64,editor=64))])
            write('weights.json',meta)
            state=dict(updates=64,completed_episodes=1)
            result=dict(**meta,train=[d],updates=updates(),state=state,after=[{}]*120)
            with zipfile.ZipFile(src/'verified.zip','w') as z:
                z.writestr('qsuccess-01.npz',b)
                z.writestr('samples.npz',aux.getvalue())
                z.writestr('plan.json',(HERE/'bundle/plan.json').read_bytes())
                for k,obj in {'result':result,'train-01':d,'answer-r01':{'review':review},'audit-01':audit,'after-expo-812701-20':{}}.items():
                    z.writestr(k+'.json',pack(obj))
            write('done.json',dict(weights=proto['weights'],archive=digest(src/'verified.zip'),state=state))
            done,meta,sub,pool,rows,ref=load_input(src,621)
            assert len(sub)==2 and len(pool)==3 and rows==updates()
            (src/'weights.npz').write_bytes(b'bad')
            with self.assertRaises(AssertionError):load_input(src,621)
    def test_preserve(self):
        d,a,b=fake_success()
        valid=validate_success(d,pack(d),a)
        assert list(valid)==['01-000','01-005','01-010']
        assert valid['01-005']['sample']['state'][0]==5.
        plan=sampling(621,valid,updates())
        assert plan==sampling(621,valid,updates()) and plan!=sampling(622,valid,updates())
        assert len(set(sum([x['online'] for x in plan],[])[:3]))==3
        a['actions'][0,0,1]=.3
        with self.assertRaises(AssertionError):validate_success(d,pack(d),a)
    def test_gate(self):
        bank={1:dict(q=[0.,0.,1.,2.,3.]),2:dict(q=[4.,1.,2.,3.,4.])}
        assert freeze_distribution(bank)>0 and bank[1]['gate'] and not bank[2]['gate']
        assert all(choose(a,bank[2],.3) is None for a in ARMS)
        assert choose('B',bank[1],.3) is None and choose('A',bank[1],.3) is None
        assert choose('D',bank[1],0)==2 and choose('D',bank[1],.99999)==3 and choose('U',bank[1],.01)==0
        assert freeze_distribution({1:dict(q=[1.]*5)})==0.
    def test_paired(self):
        data={a:outcome(a) for a in ARMS}
        result=paired(data)
        assert result['scores']['vla']['pairs']['D-B']['gains']==2
        data['B']['test'][0]['keys']=[[1]]
        with self.assertRaises(AssertionError):paired(data)
        data['B']=outcome('B');data['D']['bank_hash']='wrong'
        with self.assertRaises(AssertionError):paired(data)
    def test_restore(self):
        global SOURCE
        base=mock_model(0.);final=mock_model(.1)
        with tempfile.TemporaryDirectory() as temp:
            SOURCE=Path(temp)
            before=fingerprints(base)
            after=fingerprints(final)
            meta=dict(marks=[dict(params=before),dict(params=after)])
            names={f'{g}/{n}':x for g,sub in tensors(final).items() for n,x in sub.items()}
            np.savez(SOURCE/'weights.npz',**names)
            restored=restore(base,meta)
            assert fingerprints(restored)==after and fingerprints(base)==before
            assert tree_hash(restored.actor_train_state.opt_state)==tree_hash(base.actor_train_state.opt_state)
    def test_train(self):
        state,actor=fixture()
        fit=compile_fit(actor)
        def batch(n,v):
            actions=jnp.full((n,10,32),float(v))
            return jnp.zeros_like(actions),actions
        main,aux,online=batch(6,1),batch(2,2),batch(2,3)
        change=online[1].at[0].set(4.)
        for gain,mask,proposal,expected in [(0,[0,0],online[1],8.),(.25,[0,0],online[1],17.),(.25,[1,0],change,18.75)]:
            new,m=fit(state,jax.random.PRNGKey(0),main,aux,online,proposal,jnp.array(mask),jnp.array(gain,dtype=jnp.float32))
            self.assertAlmostEqual(float(m['total']),expected,places=4)
            self.assertAlmostEqual(float(m['identity']),0.,places=5)
            self.assertAlmostEqual(float(new.params['lora']['p0'].value),.05-.01*2*expected,places=4)
            assert new.step==1 and new.params['base'].value==state.params['base'].value
    def test_bank(self):
        global SEED,ARM,D,write,guard,MENU,extract_critic_fields,batch_encode,encode_aux_batch,_critic_key_to_storage
        from simulate import scene
        model,replay,encode_aux_batch=scene()
        SEED=621
        _critic_key_to_storage=lambda name:name
        extract_critic_fields=lambda x,*args:x
        batch_encode=lambda f,params,x,stop_gradient:x
        MENU=dict(MAIN='main',PUT='put',CLOSE='close')
        guard=lambda:None
        write=lambda path,content:path.write_bytes(pack(content))
        d,a,b=fake_success()
        window=validate_success(d,pack(d),a)
        sub={'1-CLOSE':dict(window['01-000'],label='CLOSE'),'1-PUT':dict(window['01-010'],label='PUT')}
        plan=sampling(621,window,updates())
        with tempfile.TemporaryDirectory() as temp:
            D=Path(temp)
            bank,arrays=make_bank(model,replay,window,plan)
            assert len(bank)==3 and all(x['clipped']==70 for x in bank.values())
            assert bank['01-000']['gate'] and not bank['01-010']['gate']
            assert all(abs(x['q'][4]-1.01)<1e-5 for x in bank.values())
            actual={}
            for ARM in ARMS:
                rows,hit=schedule(plan,bank)
                assert 0<hit<128
                rows=[row for row in rows if '01-000' in row['online']]
                sample=inputs(model,replay,sub,window,arrays,rows[0])
                seed,main,aux,online,alt,mask=sample
                assert main[1].shape==(6,10,32) and aux[1].shape==online[1].shape==alt.shape==(2,10,32)
                assert mask.shape==(2,) and (mask.sum()>0)==(ARM in ('D','U'))
                actual[ARM]=sample
            for k in ('A','B','U'):
                assert tree_hash(actual['D'][:4])==tree_hash(actual[k][:4])
            assert np.allclose(actual['B'][3][1],actual['B'][4])
            assert not np.allclose(actual['D'][3][1],actual['D'][4])
            assert np.array_equal(actual['D'][5],actual['U'][5])
    def test_subcommands(self):
        from unittest.mock import patch
        def query(*args):
            assert args[:3]==(deploy.ROOT+'/lease.py',digest(HERE/'bundle/manifest.json'),'start')
            return "RSIQ "+json.dumps(dict(spec=dict(arm=args[4],seed=int(args[3]),gpu=int(args[5]),manifest=args[1])))
        with patch.object(deploy,'query',query):
            assert deploy.stat('start',621,'A',1)['spec']['gpu']==1
            with self.assertRaises(AssertionError):deploy.stat('start',621,'q',0)
            with self.assertRaises(AssertionError):deploy.stat('start',621,'A',3)
    def test_no_overlap(self):
        import shutil,fcntl,re
        import unittest.mock as mock
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp).resolve()
            root=base/'qstudy'
            old=base/'online'
            src=old/'dyn621on'
            src.mkdir(parents=True)
            root.mkdir()
            for p in (HERE/'bundle').iterdir():shutil.copy(p,root/p.name)
            (src/'spec.json').write_bytes(pack({'gpu':1,'started':10}))
            (src/'run1.pid').write_text('7136')
            (src/'verified.zip').write_bytes(b'main')
            (src/'weights.npz').write_bytes(b'weights')
            (src/'qsuccess-01.npz').write_bytes(b'success')
            (src/'train-01.json').write_bytes(pack(simulated()[0]))
            (src/'done.json').write_bytes(pack(dict(state={'updates':64},weights=sha(b'weights'),archive=sha(b'main'))))
            device=['1','uuid','8','0','00000000:55:00.0']
            def command(argv,**kw):
                if '--query-compute-apps=pid' in argv:return b''
                raise AssertionError
            fake=NS(check_output=command,DEVNULL=None,STDOUT=None,Popen=mock.Mock(return_value=NS(pid=2147483647)))
            ns=dict(time=NS(time=lambda:END-6000),Path=Path,hashlib=hashlib,shutil=shutil,fcntl=fcntl,os=os,sys=NS(argv=['lease',digest(root/'manifest.json')]),
                    D=root,OLD=old,B=base,JOB=JOB,TEAM=TEAM,END=END,sp=fake,re=re,json=json)
            fns=[x for x in ast.parse((root/'lease.py').read_text()).body if isinstance(x,ast.FunctionDef)]
            exec(compile(ast.Module(fns,type_ignores=[]),'lease','exec'),ns)
            ns['gpu']=lambda:[device]*3
            start=lambda:ns['start'](621,'A',1)
            with self.assertRaises(AssertionError):start()
            (old/'dyn622off').mkdir()
            (old/'dyn622off/run1.pid').write_text('1234567')
            (old/'gpu1.lock').touch()
            with self.assertRaises(AssertionError):start()
            (src/'NEXT').touch()
            with (old/'gpu1.lock').open('rb') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):start()
            device[2]='10000'
            with self.assertRaises(AssertionError):start()
            device[2]='8'
            with mock.patch.object(fake,'check_output',lambda cmd:b'9001'):
                with self.assertRaises(AssertionError):start()
            fake.Popen.assert_not_called()
            result=start()
            assert result['spec']['gpu']==1
            assert fake.Popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES']=='1'
            assert len(fake.Popen.call_args.kwargs['pass_fds'])==2
            assert start()['pid']==result['pid']
            fake.Popen.assert_called_once()
    def test_end_to_end(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        from simulate import scene
        import contextlib
        global ARM,SEED,D,SOURCE,spec,write,guard,MENU,extract_critic_fields,batch_encode,encode_aux_batch,_critic_key_to_storage,sharding
        snippet(HERE/'bundle/engine.py',{'run','calibrate'})
        snippet(HERE/'bundle/cycle.py',{'metrics'})
        d,a,b=fake_success()
        pool=validate_success(d,pack(d),a)
        sub={'1-CLOSE':dict(pool['01-000'],label='CLOSE'),'1-PUT':dict(pool['01-010'],label='PUT')}
        seed=SEED=621
        _critic_key_to_storage=lambda name:name
        extract_critic_fields=lambda x,*args:x
        batch_encode=lambda f,params,x,stop_gradient:x
        MENU=dict(MAIN='main',PUT='put',CLOSE='close')
        guard=lambda *args:None
        write=lambda path,content:path.write_bytes(pack(content))
        sharding=NS(set_mesh=lambda _:nullcontext())
        def evaluate(model,task,i,e,mode,seed,proc):
            block=dict(cmd='MAIN',t=0,scores=[1]*16 if mode=='expo' else [],key=[seed,i],idx=0)
            row=dict(cmd='MAIN',reward=0,closed=False,placed=False)
            return dict(n=1,rows=[row],i=i,seed=seed,e=e,mode=mode,success=False,version=int(model.actor_train_state.step),decisions=[],blocks=[block],start=str(i)),[]
        manifest=digest(HERE/'bundle/manifest.json')
        with tempfile.TemporaryDirectory() as temp,patch.object(deploy,'BASE',Path(temp)),contextlib.redirect_stdout(io.StringIO()):
            SOURCE=Path(temp)/'src'
            SOURCE.mkdir()
            m0=mock_model(0.)
            m1=mock_model(.002)
            np.savez(SOURCE/'weights.npz',**{f'{g}/{n}':x for g,subgroup in tensors(m1).items() for n,x in subgroup.items()})
            proto={k:k for k in ('checkpoint','code','demo','driver','expert_end','raw_manifest','plan')}
            m=dict(protocol=proto,marks=[dict(params=fingerprints(m0)),dict(params=fingerprints(m1))])
            reference=evaluate(m0,None,20,0,'expo',812701,None)[0]
            reference['version']=64
            def read_input(*args):
                return dict(weights=digest(SOURCE/'weights.npz'),archive='archive'),m,sub,pool,updates(),reference
            for ARM in ARMS:
                model,replay,encode_aux_batch=scene()
                old=mock_model(0.)
                old.actor.__dict__.update(vars(model.actor))
                old.actor.model_config.paligemma_variant='gemma_lora'
                old.actor.mesh=None
                old.target_critic.apply_fn=model.target_critic.apply_fn
                old.batch_encoder.apply_fn=None
                old.__dict__.update({k:v for k,v in vars(model).items() if k not in vars(old)})
                name=f'q{seed}{ARM.lower()}'
                D=Path(temp)/'runs'/name
                D.mkdir(parents=True)
                spec=dict(name=name,seed=seed,arm=ARM,manifest=manifest)
                write(D/'spec.json',spec)
                (D/'plan.json').write_bytes((HERE/'bundle/plan.json').read_bytes())
                with patch.dict(globals(),episode=evaluate,load_input=read_input):
                    run(old,NS(replay_buffer=replay),None,proto)
                assert deploy.verify(name)['updates']==64
            result=deploy.compare(621)
            assert result['data']['unique_eligible']==2 and result['data']['unique_sampled']==3
            assert result['scores']['expo']['pairs']['D-B']['delta_pp']==0
if __name__=='__main__':unittest.main(verbosity=2)
