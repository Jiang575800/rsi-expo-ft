"""单卡 2 号稀疏对照、回执核验和按切点分层的后续随机性检验。"""
import time, os, json, hashlib, sys, signal, traceback
from pathlib import Path
from collections import Counter, defaultdict
from random import Random
import sparse as s
from online_sol import make_request
from robust import repeat
from analysis_run import write_report
from acquire import ROOT,STOP,gate,order
CONTROL=ROOT/'control'
OUT=ROOT/'trials'
OLD=ROOT.parent/'rsi-task1-zero-api-1213/证据/分支结果'
GROUPS=[('pilot',42),('full',142),('early',342),('full',242),('early',442),('early',542)]

def stamp(event,**info):
    rec=dict(time=time.time(),utc=time.strftime('%F %T',time.gmtime()),event=event,**info)
    s._atomic(ROOT/'heartbeat.json',rec,update=True)
    with (ROOT/'events.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(rec,flush=True)

def read(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def load_decisions():
    data={}
    for p in sorted((ROOT/'decisions').glob('pack*.json')):
        batch=read(p)
        assert p.stem=='pack'+sha(json.dumps(batch,sort_keys=True).encode())[:14]
        for name,rows in batch.items():
            assert data.setdefault(name,rows)==rows
    return data

class Missing(Exception):pass
class Replay:
    recoverable_errors=()
    def __init__(self,data,stage):
        self.data=data
        self.stage=stage
    def ask(self,init,seed,step,mode,frames):
        name=f'{self.stage}-{seed}-{init:02}'
        found=[d for d in self.data.get(name,[]) if d['step']==step]
        if len(found)!=1: raise Missing((name,step))
        d=found[0]
        assert (d['init_id'],d['seed'],d['step'],d['mode'],d['status'],d['model'],d['effort'])==(init,seed,step,mode,'completed','gpt-6.2-sol','low')
        assert d['choice'] in ('PUT','MAIN') and d['actual_model'].startswith('gpt-6.2-sol')
        digest=sha(json.dumps(make_request(mode,frames),sort_keys=True).encode())
        if digest!=d['request_hash']:raise ValueError(f'当前画面与预采教师请求不同 {name} {step}')
        return dict(d,cached=True,replayed=True)

def run_main(base,actor,fac,data):
    for stage,seed in GROUPS:
        d=OUT/f'{stage}-{seed}'
        if (d/'summary.json').exists():continue
        ready=[f'{tag}-{k}-{i:02}' in data for tag,k,i in order() if tag==stage and seed==k]
        if not all(ready): continue
        gate()
        stamp('开始对照',stage=stage,seed=seed)
        teacher=Replay(data,stage)
        def tick(event):
            gate()
            stamp('单局',batch=stage,seed=seed,index=event['index'],arm=event['arm'],init=event['init'])
        try:
            if stage=='early':
                summary=s.run_early(base,actor,fac.for_split('train'),teacher,OUT,seed,before_episode=tick)
            else:
                summary=s.run_full(base,actor,fac,teacher,OUT,seed,pilot=stage=='pilot',before_episode=tick)
            stamp('完成对照',stage=stage,seed=seed,arms=summary['arms'],mismatch=summary['prefix_mismatches'])
            write_report(OUT)
        except Exception as exc:
            stamp('对照异常',stage=stage,seed=seed,kind=type(exc).__name__,message=str(exc)[:200])
            traceback.print_exc()
            # 保留原始记录并继续核验不受影响的批次。
            if stage=='pilot':return
    if not (OUT/'稀疏实验报告.md').exists() and list(OUT.glob('*/summary.json')):
        try:write_report(OUT)
        except Exception:traceback.print_exc()

def sources(data):
    # 两种真实问法在历史现场的选择均封存。不把同一现场的不同后续动作算成新现场。
    for p in sorted(OLD.glob('*.json')):
        k=p.stem
        if k not in panels:continue
        old=read(p)
        yield 'legacy-'+k,'test',old,panels[k]
    for name,rows in sorted(data.items()):
        if not rows:continue
        row=next((d for d in rows if d['choice']=='PUT'),next((d for d in rows if d['step']==100),rows[0]))
        stage,seed,i=name.split('-')
        t=row['step']
        p=ROOT/'obs'/name
        frames=[(p/f'{t-lag}.png').read_bytes() for lag in (20,10,0)]
        assert Replay(data,stage).ask(int(i),int(seed),t,'entry',frames)['choice']==row['choice']
        traj=read(p/'path.json')['rows'][:t]
        original=dict(init=int(i),seed=int(seed),cut=t,rows=[dict(action=a,state=b) for a,b in traj])
        yield name,('train' if stage=='early' else 'test'),original,dict(strict=row['choice'],request=row['request_hash'])

def rollup():
    cells=defaultdict(Counter); completed=0
    for path in sorted((ROOT/'robust').glob('*/pairs/*.json')):
        x=read(path)
        a,b=x['control'],x['guided']
        tag=x['case'].split('-')[0]
        key=f"{tag}/{x['decision']['strict']}/{b['duration']}步"
        c=cells[key];c['配对']+=1;c['主令成功']+=int(a['success']);c['短令成功']+=int(b['success'])
        c['救回']+=int(b['success'] and not a['success']);c['损失']+=int(a['success'] and not b['success'])
        c['主令50步抬升']+=int(a['lift50']);c['短令50步抬升']+=int(b['lift50']);completed+=1
    lines=['# 相同介入现场的动作随机性复核','','同一现场重复抽取后续动作。每行按现场来源、真实 Sol 原提示的选择和强制短令时长分组。MAIN 层检验若改给短令会怎样。不同后续随机种子不增加独立布局数。不能按配对行数估计独立样本的置信度。完整任务和等步数结果另见稀疏实验报告。','',
           '| 来源 / 判令 / 时长 | 分支对 | 主令成功 | 短令成功 | 救回 | 损失 | 主令 50 步内抬碗 | 短令 50 步内抬碗 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,c in sorted(cells.items()):
        lines.append('| '+k+' | '+' | '.join(str(c[j]) for j in ('配对','主令成功','短令成功','救回','损失','主令50步抬升','短令50步抬升'))+' |')
    s._atomic(ROOT/'分支汇总.md',('\n'.join(lines)+'\n').encode(),update=True)
    s._atomic(ROOT/'分支汇总.json',dict(测量时刻=time.time(),完成配对=completed,分层=dict(cells)),update=True)
    return completed

def robustness(base,actor,fac,items,index):
    seed=1000042+index*100
    branch=ROOT/'robust'/str(seed)
    pool=list(items);Random(seed).shuffle(pool)
    finished=errors=0
    for duration in (50,25,75):
        for name,split,src,choice in pool:
            dst=branch/'pairs'/f'{name}-{duration:02}.json'
            if dst.exists():continue
            gate()
            if (ROOT/'decisions').stat().st_mtime>started_set:return False
            control=branch/'a'/f'{name}.json'
            try:
                stamp('复核现场',seed=seed,case=name,duration=duration)
                factory=fac.for_split(split)
                if not control.is_file():
                    a=repeat(base,actor,factory,src,seed,'MAIN',50)
                    s._atomic(control,a)
                a=read(control)
                gate()
                b=repeat(base,actor,factory,src,seed,'PUT',duration)
                assert a['cut_state']==b['cut_state'] and a['key']==b['key'] and a['tokens']!=b['tokens']
                s._atomic(dst,dict(case=name,split=split,decision=choice,control=a,guided=b))
                finished+=1
                if finished==1 or finished%30==0:rollup()
            except Exception as exc:
                errors+=1
                stamp('分支异常',case=name,kind=type(exc).__name__,message=str(exc)[:160])
                traceback.print_exc()
                if errors>=4:raise
    return True

def run(base,actor,fac):
    global started_set,panels
    gate();signal.alarm(max(1,int(STOP-time.time())))
    OUT.mkdir(exist_ok=True)
    panels={}
    for tag,file in [('strict','panel.json'),('phase','stage_panel.json')]:
        for row in read(CONTROL/file)['answers']:
            d=row['decision']
            assert d['model']=='gpt-6.2-sol' and d['status']=='completed' and d['effort']=='low'
            p=panels.setdefault(row['candidate'],{})
            p[tag]=d['choice'];p[tag+'_hash']=d['request_hash']
    from acquire import get
    last=set()
    # 先实时验收试跑和首轮。已预采部分按回执继续，未完成部分继续预采。
    for stage,seed,i in order():
        gate()
        if not (ROOT/'obs'/f'{stage}-{seed}-{i:02}'/'complete.json').exists():
            ready=load_decisions()
            now={pair for pair in GROUPS if all(f'{t}-{k}-{j:02}' in ready for t,k,j in order() if (t,k)==pair)}
            if now!=last:
                run_main(base,actor,fac,ready);last=now
            get(base,actor,fac.for_split('train' if stage=='early' else 'test'),stage,seed,i)
    idx=0;previous=None
    while True:
        gate()
        started_set=(ROOT/'decisions').stat().st_mtime
        data=load_decisions()
        if previous!=len(data):
            stamp('真实决策交接',received=len(data),queries=sum(map(len,data.values())))
            run_main(base,actor,fac,data)
            previous=len(data)
        items=list(sources(data))
        if len(items)<14:raise RuntimeError('缺少历史现场')
        if robustness(base,actor,fac,items,idx):
            stamp('完成一轮后续动作复核',group=idx,cases=len(items),pairs=rollup())
            idx+=1
