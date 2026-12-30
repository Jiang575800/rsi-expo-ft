"""汇总任务 5 的同局数对比、任务 1 的撤教师配对，不将重复动作种子当作独立布局。"""
from pathlib import Path
import json,zipfile,hashlib,statistics,sys
import numpy as np
root=Path(__file__).resolve().parent
base=root/'evidence'
fixed=Path(__file__).resolve().parents[1]/'history/任务1每10步动态引导-20261229/回执'
def read(p):return json.loads(p.read_bytes())
def boot(x):
    assert len(x)==30
    y=np.random.default_rng(621).choice(np.array(x),size=(20000,30)).mean(axis=1)*100
    return np.round(np.quantile(y,[.025,.975]),2).tolist()
def compare(a,b):
    assert set(a)==set(b)
    diff={k:int(b[k])-int(a[k]) for k in sorted(a)}
    v=np.array(list(diff.values())).reshape(30,-1).mean(1)
    return {'原':int(sum(a.values())),'新':int(sum(b.values())),'总':len(a),'救回':list(k for k,d in diff.items() if d>0),'丢失':list(k for k,d in diff.items() if d<0),'净百分点':round(v.mean()*100,2),'按布局95%区间':boot(v)}
def online(group):
    z=zipfile.ZipFile(max(base.glob(group+'-*.zip'),key=lambda p:p.stat().st_mtime))
    assert z.testzip() is None
    rr=[json.loads(l) for l in z.read('episodes.jsonl').splitlines() if l] if 'episodes.jsonl' in z.namelist() else []
    t=json.loads(z.read('transitions.json'))
    observations={}
    def elapsed(i):
        return rr[i-1]['performance']['outer_update_seconds']
    for i,d in enumerate(rr,1):
        assert d['completed_episodes']==i and d['complete'] and d['optimizer_updates']['actor']==0
        if group=='C':assert d['updates']==max(i-10,0)*3 and d['optimizer_updates']['critic']==10*d['updates']
        elif group=='A':assert d['updates']==d['eligible_steps']//40 and d['optimizer_updates']['critic']==20*d['updates']
        if str(i) not in t or str(i-1) not in t or i<12:continue
        # 相邻两局最后一条转移的落盘间隔包括前局更新和本局采集。转为本局采集+本局更新。
        collect=t[str(i)]-t[str(i-1)]-elapsed(i-1)
        observations[i]={'局':i,'控制步':d['steps'],'成功':d['success'],'外层':d['updates_this_episode'],'更新秒':round(elapsed(i),3),'采集及其他秒':round(collect,3),'合计秒':round(collect+elapsed(i),3)}
    tests={}
    for n in z.namelist():
        if not n.endswith('complete.json'):continue
        tag=n.split('/')[0];c=json.loads(z.read(n))
        tests[tag]={}
        for mode in ('base','expo'):
            s=json.loads(z.read(tag+'/qonline-'+mode+'.json'))
            wins={int(m['初态']):m['整任务成功'] for m in s['逐局']}
            assert len(s['逐局'])==30 and set(wins)==set(range(20,50)) and sum(wins.values())==s['整任务成功']==c['scores'][mode]
            assert c['updates']==s['更新']
            tests[tag][mode]=wins
    return observations,tests
def timing(a,b):
    # 两组均剔除首次编译、任一组 U032 评估及检查点写盘周边，固定相同局号。
    ids=sorted((set(a)&set(b)&set(range(12,61)))-{17,18,21,22,40,41,60})
    print('共同比较局',ids)
    def result(x):
        s=[x[i] for i in ids]
        totals=[item['合计秒'] for item in s]
        return dict(平均秒=round(statistics.mean(totals),2),中位秒=round(statistics.median(totals),2),均更新秒=round(statistics.mean(r['更新秒'] for r in s),2),每千步秒=round(1000*sum(totals)/sum(r['控制步'] for r in s),2),最快秒=min(totals),最慢秒=max(totals))
    if not ids:return None
    old,new=result(a),result(b)
    return dict(局号=ids,旧=old,新=new,加速倍数=round(old["平均秒"]/new["平均秒"],3),三卡相对双卡的卡时比=round(3*new["平均秒"]/(2*old["平均秒"]),3))
def rows(path):
    z=zipfile.ZipFile(path/'verified.zip')
    assert not z.testzip() and hashlib.sha256((path/'verified.zip').read_bytes()).hexdigest()==read(path/'done.json')['archive']
    r=json.loads(z.read('result.json'))
    assert r['state']['updates']==64
    return r
def paired(l,r):
    def collect(x,m):
        p={(v['i'],v['seed']):v for v in x if v['mode']==m}
        assert len(p)==60 and all(v['calls']==0 for v in p.values())
        return p
    tests={}
    for m in ['expo','vla']:
        a,b=collect(l,m),collect(r,m)
        assert set(a)==set(b) and all(a[k]['start']==b[k]['start'] for k in a)
        tests[m]=compare({k:v['success'] for k,v in a.items()},{k:v['success'] for k,v in b.items()})
    return tests
def analyze():
    runs=root/'demo/runs'
    prior=read(root/'demo/prior621/before.json')
    a,b=rows(fixed/'hr1229off'),rows(fixed/'hr1229on')
    assert a['marks'][0]['params']==b['marks'][0]['params']
    report={'固定时机开关':paired(a['after'],b['after']),'固定开启对初始':paired(prior,b['after'])}
    for seed in range(621,636):
        on=runs/f'dyn{seed}on';off=runs/f'dyn{seed}off'
        if not (on/'checked.json').exists():continue
        c=rows(on)
        if seed!=621:
            report[f'{seed}训练前后']=paired(c['before'],c['after'])
        elif (root/'same621/runs/before621/checked.json').exists():
            report[f'{seed}训练前后']=paired(read(root/'same621/runs/before621/before.json'),c['after'])
        if not (off/'checked.json').exists():continue
        d=rows(off)
        assert c['marks'][0]['params']==d['marks'][0]['params']
        assert [x['main'] for x in c['updates']]==[x['main'] for x in d['updates']]
        report[f'{seed}动态开关']=paired(d['after'],c['after'])
    return report
if __name__=='__main__':
    if 'demo' in sys.argv:
        report=analyze()
        for name,modes in report.items():
            for mode,results in modes.items():print(name,mode,{k:len(v) if k in ['救回','丢失'] else v for k,v in results.items()})
        (base/f'任务1布局配对-{len(report)}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if 'expo' in sys.argv:
        a,x=online('A'); b,y=online('C') if list(base.glob('C-*.zip')) else ({},{})
        sp=timing(a,b)
        print('计时',sp)
        results={'计时':sp,'旧组逐局':a,'新组逐局':b,'评估':{}}
        for tag in y:
            report=results['评估'][tag]={'自身起点':{},'同阶段旧组':{}}
            for mode in ['base','expo']:
                report['自身起点'][mode]=compare(y['U000'][mode],y[tag][mode])
                if tag in x:report['同阶段旧组'][mode]=compare(x[tag][mode],y[tag][mode])
            print(tag,'新参数与自身起点',compare(y['U000']['expo'],y[tag]['expo']))
            if tag in x:print('旧参数与新参数',compare(x[tag]['expo'],y[tag]['expo']))
        if y:(base/f'任务5同局比较-{max(b,default=0):03d}-{len(y)}.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
