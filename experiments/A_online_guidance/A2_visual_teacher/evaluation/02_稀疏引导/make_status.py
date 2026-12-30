"""只读实验产物并在同一私有目录写入聚合结果。无需网络或 GPU。"""
from pathlib import Path
import collections, time, json, os, fcntl, sys, statistics, hashlib, traceback
from datetime import datetime, timezone, timedelta
ROOT=Path('/trisol/output/rsi-guide-single-1221')
END=1798030740

def local(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')

def read(p):
    return json.loads(p.read_bytes())

def publish(p,content):
    pending=p.with_suffix(p.suffix+'.tmp')
    pending.write_text(content)
    pending.replace(p)

def grouping(root):
    combined=collections.defaultdict(lambda:collections.defaultdict(list))
    missing=0
    for p in sorted((root/'robust').glob('*/pairs/*.json')):
        d=read(p)
        a,b=d['control'],d['guided']
        if (a['cut_state'],a['seed'],a['key'],a['prefix_sha256'])!=(b['cut_state'],b['seed'],b['key'],b['prefix_sha256']) or a['tokens']==b['tokens']:
            missing+=1;continue
        group=(d['case'].split('-')[0],d['decision']['strict'],b['duration'])
        combined[group][d['case']].append((a,b))
    rows=[]
    for (section,choice,t),cases in sorted(combined.items()):
        cell=dict(来源=section,原判=choice,短令步数=t,现场数=len(cases),分支对数=sum(map(len,cases.values())),
                  最少重复=min(map(len,cases.values())),最多重复=max(map(len,cases.values())))
        for field,label in [('lift50','50步抬碗'),('lift75','75步抬碗'),('success','终局')]:
            effects=[statistics.mean(int(b[field])-int(a[field]) for a,b in reps) for reps in cases.values()]
            cell[label]=round(statistics.mean(effects)*100,2)
            if field=='success':
                cell['改善现场']=sum(v>0 for v in effects)
                cell['损失现场']=sum(v<0 for v in effects)
        rows.append(cell)
    return rows,missing

def generate(root,final=False):
    status=read(root/'watch.json')
    known={}
    for folder in ['decisions','pending']:
        for p in (root/folder).glob('pack*.json'):
            value=read(p)
            assert hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:14]==p.stem[4:]
            for k,v in value.items():assert known.setdefault(k,v)==v
    now=time.time()
    paths=sorted((root/'trials').glob('*-*/episodes/*.json'))
    panels=[read(root/'control'/f)['summary'] for f in ('panel.json','stage_panel.json')]
    info=[f'# 在线引导单卡实验进度','',f'更新时间 {local(now)}（北京时间）。卡 2 号，截止 {local(END)}。巡检最近状态为{status["kind"]}，记录时间 {status["utc"]+" UTC"}。','',
          f'已接收 {len(known)}/104 条主令前缀的真实选择，共 {sum(map(len,known.values()))} 次有效判断。另有两种提示在同一批 24 例复判上的 48 次诊断。正式分析以实际走到的判断点为准。已保存 {len(paths)} 局，含先导。','',
          '## 选择固定放碗指令的两种提示','',
          '| 提示条件 | 12 个建议切换中选放碗 | 12 个建议保持中选放碗 | 14 对历史选路成功 | 救回 | 损失 |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
    for label,p in zip(('原停滞提示','阶段提示，仅诊断'),panels):
        m=p['分层选放碗']
        info.append(f'| {label} | {m["切到放碗"]} | {m["保持主命令"]} | {p["选路后"]} | {p["救回"]} | {p["损失"]} |')
    info+=['','全程主令在这些历史现场中成功 11/14。正式实验用原提示。历史选路和新仿真分开统计。','',
           '## 完整任务与等步数','',
           '在首次放碗指令生效前，两组的策略输入始终相同。先采集这些主令画面，交给真实的 Sol low 判断。复演时对每次请求重新计算完整内容摘要，只有匹配才能使用该回执。没有把后续画面提供给之前的决策。等待时间和每小时成功数不代表在线部署速度。','']
    rows,missing=grouping(root)
    if (root/'trials/稀疏实验报告.md').exists():info+=['详见本页末尾的按批次核验表。','']
    info+=['## 同一现场更换后续动作种子','',
           '下表比较强制执行放碗和继续主令。按现场先算两路差，再对现场等权平均，单位为百分点。原判 PUT 的行估计已介入现场的短令作用，原判 MAIN 的行用于检查错过的机会。不能把它们作为新增的独立整任务测试局。不同批次和时长的已完成现场可能不同。','',
           '| 来源 | 原判 | 短令步 | 现场数 | 配对数 | 每现场重复范围 | 50 步抬升差 | 75 步抬升差 | 终局成功差 | 改善 / 损失现场 |',
           '| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |']
    for d in rows:
        source={'full':'测试','early':'训练初态','pilot':'先导','legacy':'历史封存'}[d['来源']]
        info.append(f'| {source} | {d["原判"]} | {d["短令步数"]} | {d["现场数"]} | {d["分支对数"]} | {d["最少重复"]}–{d["最多重复"]} | {d["50步抬碗"]:+.2f} | {d["75步抬碗"]:+.2f} | {d["终局"]:+.2f} | {d["改善现场"]} / {d["损失现场"]} |')
    info+=['',f'分支指纹、随机键或语言对照检查未通过 {missing} 对。只计两条分支都已完成的配对。训练初态扩展包括预采集但未在 2,200 步内抵达的现场。','']
    m=root/'trials/稀疏实验报告.md'
    if m.exists():info.append(m.read_text())
    err=[]
    for line in (root/'events.jsonl').read_text().splitlines():
        if '异常' in line:err.append(json.loads(line))
    info+=['',f'运行过程累计记录 {len(err)} 条执行异常。未完成的批次不能视为成功或失败。']
    pub=dict(更新时间=local(now),截止=local(END),进程状态=status,已交接场景=len(known),正式预采有效判断=sum(map(len,known.values())),
             已落盘局数含先导=len(paths),分支汇总=rows,分支异常数=missing,运行异常数=len(err),近期异常=err[-5:],截止复核=final)
    publish(root/'运行汇总.json',json.dumps(pub,ensure_ascii=False,indent=2))
    publish(root/'运行汇总.md','\n'.join(info)+'\n')
if __name__=='__main__':
    os.umask(0o077)
    lock=(ROOT/'status.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        final=time.time()>=END-17 or (ROOT/'STOP').exists()
        try:generate(ROOT,final)
        except Exception:traceback.print_exc()
        if final or '--once' in sys.argv:break
        time.sleep(min(300,max(1,END-time.time()-16)))
