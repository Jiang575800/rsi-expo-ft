"""只读复核首批 30 对旧对照，执行保存的动作并比对每一步的观测和物理状态。"""
from pathlib import Path
import os, sys, json, hashlib, zipfile, time
from contextlib import closing
D=Path(__file__).resolve().parent
R=D.parent
B=R/'stage/batches/t1-4200042'
sys.path[:0]=[str(R/'stagecode'),str(R/'v1')]
import stage_run as st
import rsi_single as u
from sparse import MAIN, PUT, require, _atomic, _read, _frame

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check():
    require(sha(B/'result.json')=='3889bef02a30861aa8f973d855d7c1644b4ed799542ba000e3e5edef5c2b6f9e'
        and sha(B/'protocol.json')=='dc59c6b8056d24cd78dd904e9ee00846e947e70bbb51eeb2e9e1c814c31efd30','原始批次变更')
    p=_read(B/'protocol.json')
    require([p[k] for k in ('task','seed','main','next','length','stability','weight','cap')]==
            [1,4200042,MAIN,PUT,50,5,u.WEIGHTS,250],'旧配置不符')
    out=[]
    for i,item in enumerate(_read(B/'result.json')['items'],20):
        d=B/item['session']/f'{i:02}'
        a=_read(d/'A.json')
        require(i==item['init']==a['init'] and a['seed']==4200042 and a['task']==1 and
            a['cut'] is None and a['step']==len(a['rows']) and a['cap']==250,'配对异常')
        require(st.first(a)==item['anchor']==item['arms']['S']['cut'],'旧 S 时间错误')
        pool={None:('A',a)}
        ref={}
        for k in ('A','S','M'):
            arm=item['arms'][k]
            t=arm['cut']
            if t not in pool:
                b=_read(d/(k+'.json'))
                st.assert_pair(a,b,t)
                require(b['length']==50,'短令长度不符')
                pool[t]=(k,b)
            source,b=pool[t]
            require(st.brief(b,item['anchor'])==arm and b['step']==len(b['rows']) and
                len(b['blocks'])==(b['step']+4)//5 and all(
                    v['step']==j*5 and v['prompt']==(PUT if t and t<=j*5<t+50 else MAIN)
                    for j,v in enumerate(b['blocks'])),'旧指令或结果不符')
            require(b['success']==(b['rows'][-1]['stage'] and b['rows'][-1]['target']),'终态错误')
            ref[k]=dict(**arm,archive=source,sha=sha(d/(source+'.json')))
        out.append(dict(init=i,seed=a['seed'],path=str(d.relative_to(B)),arms=ref,
                        states=''.join('1' if v['stage'] else '0' for v in a['rows'])))
    require(len(out)==30 and [sum(x['arms'][k]['success'] for x in out) for k in 'ASM']==[14,18,14],
            '总数不符')
    _atomic(D/'controls.json',out)
    print('原档校验通过',len(out),sum((x['arms']['A']['step']-1)//5 for x in out),flush=True)
    return out

def render(all_cases):
    u.configure()
    for name,digest in u.MODULES.items():u.checked(u.ENGINE/name,digest)
    for name,digest in u.SOURCES.items():u.checked(u.CODE/name,digest)
    import task1_zero_api as base
    cfg,_,_=st.settings(1)
    factory=u.Factory(cfg,split='test')
    dst=D/'obs'
    dst.mkdir(exist_ok=True)
    for x in all_cases:
        if (D/'PAUSE').exists():return
        i=x['init']
        d=B/x['path']
        a=_read(d/'A.json')
        final=dst/f'{i}.zip'
        meta=dst/f'{i}.json'
        if meta.exists():
            require(sha(final)==_read(meta)['sha'],'已封存画面变化')
            continue
        tmp=final.with_suffix('.part')
        t0=time.time()
        limit=((a['step']-1)//5)*5
        with closing(factory()) as env,zipfile.ZipFile(tmp,'w') as z:
            obs=env.reset(init_id=i)
            goals=st.Goals(env,1)
            require(base.fingerprint(env,obs)==a['start'] and a['origin']==goals.observe(),'初态不符')
            for t,v in enumerate(a['rows'][:limit],1):
                obs,_,done,timeout=env.step(v['action'])
                require(t==v['step'] and not done and not timeout and base.fingerprint(env,obs)==v['state']
                    and all(v[k]==w for k,w in goals.observe().items()),f'{i} 第 {t} 步不符')
                buf=_frame(obs)
                if (d/'frames'/f'{t}.png').is_file():
                    require(buf==(d/'frames'/f'{t}.png').read_bytes(),'原图不符')
                z.writestr(f'{t}.png',buf)
        os.replace(tmp,final)
        _atomic(meta,dict(init=i,n=limit,sha=sha(final),a_sha=x['arms']['A']['sha'],size=final.stat().st_size))
        print('观测核对完成',i,limit,round(time.time()-t0,1),flush=True)
    _atomic(D/'rendered.json',dict(count=len(all_cases),controls=sha(D/'controls.json')))

if __name__=='__main__':
    os.umask(0o077)
    cases=check()
    if sys.argv[1:]==['render']:render(cases)
