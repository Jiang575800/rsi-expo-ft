"""核对原始教师回执、真实轨迹、归档、采样及终测。按物理布局配对。"""
from settings import *
import zipfile,math,collections,traceback,io
import numpy as np
sys.path.insert(0,str(BASE/'bundle'))
from dispatch import check_episode
from rules import audit,choose
def evaluate(m,d,version):
    check_episode(d)
    assert d['version']==version and not d['decisions'] and len(d['rows'])==d['n'] and d['mode'] in ('vla','expo')
    assert all(d[k]==m[k] for k in ('version','seed','i','start','mode','success','n'))
    assert m['calls']==m['close_steps']==m['put_steps']==0 and (d['n']==250 or d['success'])
    for i,x in enumerate(d['rows'],1):
        assert x['cmd']=='MAIN' and x['step']==i and len(x['action'])==7
        assert x['terminal']==(i==len(d['rows']))
        assert x['reward']==float(x['closed'] and x['placed'])==float(d['success'] and i==d['n'])
    for b in d['blocks']:
        if d['mode']=='vla':assert b['idx']==0 and not b['scores']
        else:assert len(b['scores'])==16 and int(np.argmax(b['scores']))==b['idx'] and np.isfinite(b['scores']).all()
def phase(rows,get,stage):
    expected={(mode,s,i) for mode in ('vla','expo') for s in (812701,812702) for i in range(20,50)}
    assert len(rows)==120 and {(m['mode'],m['seed'],m['i']) for m in rows}==expected
    starts={}
    keys={}
    for m in rows:
        d=get(f"{stage}-{m['mode']}-{m['seed']}-{m['i']}.json")
        evaluate(m,d,0 if stage=='before' else 64)
        assert starts.setdefault(m['i'],m['start'])==m['start']
        for b in d['blocks']:
            assert keys.setdefault((d['i'],d['seed'],b['t']),b['key'])==b['key']
    return {mode:sum(int(x['success']) for x in rows if x['mode']==mode) for mode in ('vla','expo')}
def prior():
    folder=BASE/'prior621'
    init=read(folder/'run1-init.json')
    assert init==read(W1/'run1-init.json') and init['checkpoint']==SFT and init['expert_end']==6475
    assert init['plan']==PLAN and init['decision_interval']==10 and '--seed=621' in init['args']
    rows=read(folder/'before.json')
    result=phase(rows,lambda n:read(folder/n),'before')
    files={p.name:sha(p.read_bytes()) for p in sorted(folder.glob('*.json'))}
    assert len(files)==122
    proof=dict(source='__RSI_TEAM_PRIMARY__/__RSI_JOB_PRIMARY__/dyn10task11229',episodes=len(rows),steps=sum(m['n'] for m in rows),success=result,files=files)
    save(BASE/'prior621-receipt.json',proof)
    print(result,proof['steps'],sha(pack(files)))
def compare(seed):
    on,off=[BASE/'runs'/f'dyn{seed}{suffix}' for suffix in ('on','off')]
    if any(not (p/'checked.json').exists() for p in (on,off)):return
    a,b=(read(p/'checked.json') for p in (on,off))
    assert a['initial']==b['initial']
    result={}
    for mode in ('expo','vla'):
        gains=losses=0
        keys={}
        points=[]
        for i in range(20,50):
            vals=[]
            for s in (812701,812702):
                y,x=[r['test'][f'{mode}-{s}-{i}'] for r in (a,b)]
                assert y['start']==x['start']
                for rec in (x,y):
                    for t,key in enumerate(rec['keys']):assert keys.setdefault((i,s,t),key)==key
                gains+=int(y['success'] and not x['success'])
                losses+=int(x['success'] and not y['success'])
                vals.append(int(y['success'])-int(x['success']))
            points.append(sum(vals)/2)
        rng=np.random.default_rng(seed)
        dist=rng.choice(points,(20000,30),replace=True).mean(axis=1)
        result[mode]=dict(on=a['success'][mode],off=b['success'][mode],gains=gains,losses=losses,delta_pp=round((gains-losses)*100/60,3),layout_ci_pp=np.quantile(dist*100,[.025,.975]).round(2).tolist())
    save(BASE/'runs'/f'pair-{seed}.json',dict(seed=seed,paired=result,on=a['archive'],off=b['archive']))
    print('撤教师配对差异',result)
def verify(name):
    seed,on=args(name)
    out=BASE/'runs'/name
    done=read(out/'done.json')
    zpath=out/'verified.zip'
    assert sha(zpath.read_bytes())==done['archive']
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        get=lambda n:json.loads(z.read(n))
        result=get('result.json')
        p=result['protocol']
        assert p==read(out/'weights.json')['protocol']
        assert p['seed']==seed and p['hindsight']==on and p['weights']==done['weights']
        assert p['spec']==read(out/'spec.json') and p['spec']['job']==JOB and p['spec']['team']==TEAM
        assert p['checkpoint']==SFT and p['reconstruction']['tensors']==71 and p['plan']==PLAN
        assert p['expert_end']==6475 and p['decision_interval']==10 and p['update_budget']==64
        assert p['files']=={n:sha((BASE/'bundle'/n).read_bytes()) for n in p['files']}
        assert result['state']==done['state'] and len(result['updates'])==result['state']['updates']==64
        mark=result['marks'][-1]
        assert mark['counters']['critic']==1280 and mark['counters']['editor']==mark['counters']['actor']==64
        with np.load(out/'weights.npz',allow_pickle=False) as packdata:
            expected={g+'/'+k:h for g,group in mark['params'].items() for k,h in group.items()}
            assert set(packdata.files)==set(expected)
            for k,h in expected.items():assert sha(packdata[k].tobytes())==h
        if on and seed!=621:phase(result['before'],get,'before')
        else:assert result['before']==[]
        test={}; successes=phase(result['after'],get,'after')
        for m in result['after']:
            k=f"{m['mode']}-{m['seed']}-{m['i']}"
            d=get('after-'+k+'.json')
            test[k]=dict(start=m['start'],success=m['success'],keys=[b['key'] for b in d['blocks']])
        windows={};used=[];signatures=set();success_windows=0
        assert {f for f in z.namelist() if f.startswith('qsuccess-')}=={f"qsuccess-{x['e']:02d}.npz" for x in result['train'] if on and x['success'] and x['n']>=10}
        for e,m in enumerate(result['train'],1):
            tr=f'train-{e:02d}.json'
            d=get(tr)
            check_episode(d)
            assert d['seed']==seed+e and d['e']==e and d['i']==m['i'] and d['i']<14
            assert m['version']==d['version']
            if on and d['success'] and d['n']>=10:
                ticks=np.arange(0,d['n']-9,5,dtype=np.int32)
                with np.load(io.BytesIO(z.read(f'qsuccess-{e:02d}.npz')),allow_pickle=False) as q:
                    assert q['source'].item()==q['train_sha256'].item()==sha(z.read(tr))
                    assert np.array_equal(q['t'],ticks) and q['t'].dtype==np.int32
                    for k in ('e','i','seed','version','n'):assert q[k].item()==d[k]
                    for k in ('image','wrist_image'):
                        images=q[k]
                        assert images.dtype==np.uint8 and images.shape==(len(ticks),256,256,3)
                    assert q['state'].shape==(len(ticks),8) and np.isfinite(q['state']).all()
                    a=q['actions'];c=q['cmd'];f=q['fingerprint']
                    for j,t in enumerate(ticks):
                        chunk=d['rows'][int(t):int(t)+10]
                        assert np.array_equal(a[j],np.asarray([x['action'] for x in chunk],np.float32))
                        assert c[j].tolist()==[x['cmd'] for x in chunk]
                        assert f[j]==(d['start'] if t==0 else d['rows'][int(t)-1]['state'])
                    success_windows+=len(ticks)
            for event in d['decisions']:
                key=f"g{e:02d}-{event['t']}"
                a='answer-'+key+'.json'
                assert event==get(a)==read(out/a) and sha((out/(key+'.zip')).read_bytes())==event['input']
                invoice=read(out/'calls/guide'/(key+'.json'))
                assert event['threads']==[invoice['thread_id']] and invoice['request']==sha(pack(invoice['input']))
                assert invoice['output']['choice']==event['choice'] and invoice['usage']['output_tokens']>0
                signatures.add(invoice['thread_id'])
            rec=get(f'audit-{e:02d}.json')
            if on:
                response=get(f'answer-r{e:02d}.json')
                assert sha((out/f'r{e:02d}.zip').read_bytes())==response['input']
                checked=audit(d,response['review'],sha(z.read(tr)))
                assert rec['windows']==checked['windows']
                for q,stage in zip(response['review']['threads'],('find','evidence'),strict=True):
                    c=read(out/f'calls/relabel/rl{e}_{stage}.json')
                    assert c['thread_id']==q and c['request']==sha(pack(c['input'])) and c['usage']['output_tokens']>0
                    signatures.add(q)
            else:assert not rec['windows'] and not rec['events']
            for w in rec['windows']:windows[w['id']]=w
        for u in result['updates']:
            assert all(0<=i<6475 for i in u['main']) and len(u['main'])==6
            assert u['draw']['online_bc_draws']==0 and u['draw']['demo_bc_draws']==6
            assert u['aux_weight']==(.25 if on else 0.)
            assert len(u['ids'])==(2 if on else 0)
            assert u['prompts']==[windows[i]['label'] for i in u['ids']]
            used.extend(u['ids'])
        assert used==result['used'] and bool(used)==on
        summary=dict(archive=done['archive'],name=name,initial=sha(pack(result['marks'][0]['params'])),test=test,success=successes,updates=64,
                     guides=sum(x['calls'] for x in result['train']),shared=len(list((out/'shared').glob('*.json'))),distinct=len(signatures),
                     train=result['state'],success_windows=success_windows,windows=len(windows),drawn=len(used),failure_drawn=sum(not windows[i]['success'] for i in used))
        save(out/'checked.json',summary)
        print(name,successes,len(used),len(signatures))
    compare(seed)
if __name__=='__main__':
    n=sys.argv[1]
    if n=='prior':prior()
    else:
        args(n)
        try:verify(n)
        except Exception:
            save(BASE/'runs'/n/'check-failed',traceback.format_exc().encode(),mutable=True)
            raise
