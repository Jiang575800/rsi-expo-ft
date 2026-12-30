"""Q72-002. CPU-only report from committed evidence. Never submit queue entries."""
from pathlib import Path
import time,os,hashlib,json,statistics,random,datetime,re,collections
PLAN='75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0'
ROOT=Path(__file__).resolve().parent
def check(v):
 if not v:raise ValueError('evidence mismatch')
def stamp(t):
 return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
def live(w,t,end,stop):
 return not stop and t<end and w.get('held') is True and -5<=t-w['utc']<=180
def trials(z,n):
 rows=z['逐局']
 check(z['更新']==n and z['局数']==len(rows)==30 and sorted(x['初态'] for x in rows)==list(range(20,50)))
 for r in rows:
  k=r['入屉'];ok=r['整任务成功']
  check(type(ok)==bool and 0<r['步']<=200 and (k is None or 0<=k<=r['步']) and (not ok or k is not None))
 check(sum(x['整任务成功'] for x in rows)==z['整任务成功'])
 return {x['初态']:x for x in rows}
def count(a):
 rows=list(a.values())
 return [sum(r['整任务成功'] for r in rows),sum(r['入屉'] is None for r in rows),
 sum(r['入屉'] is not None and not r['整任务成功'] for r in rows),sum(not r['整任务成功'] and r['步']==200 for r in rows)]
def pair(a,b):
 check(a.keys()==b.keys())
 d=[int(a[i]['整任务成功'])-int(b[i]['整任务成功']) for i in a]
 t=[a[i]['入屉']-b[i]['入屉'] for i in a if None not in (a[i]['入屉'],b[i]['入屉'])]
 return [d.count(1),d.count(-1),len(t),statistics.median(t) if t else None]
def cluster(pairs):
 # Each resampled layout carries all training seeds with it.
 vals=[statistics.mean(int(a[i]['整任务成功'])-int(b[i]['整任务成功']) for a,b in pairs) for i in range(20,50)]
 rng=random.Random(20261217)
 sims=sorted(sum(rng.choices(vals,k=30))/30 for _ in range(5000))
 return [round(x*100,2) for x in (statistics.mean(vals),sims[125],sims[4874])]
def audit_pairs(rows,report,eps):
 check(len(rows)==642 and len({(x['episode'],x['start'],x['rep']) for x in rows})==642)
 for k,more,total,blocks in [('main',False,552,184),('extra',True,90,6)]:
  group=[x for x in rows if (x['rep']>=3)==more]
  counts=collections.Counter((x['episode'],x['start']) for x in group)
  check(len(group)==total and len(counts)==blocks and set(counts.values())=={total//blocks})
  check(all((3<=x['rep']<18 if more else 0<=x['rep']<3) and x['match_original_images'] for x in group))
  r=report[k];dis=[x for x in group if x['delta_success']!=0]
  check(r['discordant']==len(dis) and r['correct_discordant']==sum(x['delta_success']*x['delta_q']>eps for x in dis))
  check(r['alternative_only']==sum(x['delta_success']==1 for x in dis) and r['recorded_only']==sum(x['delta_success']==-1 for x in dis))
  for field,key in [('direction_discordant','delta_success'),('direction_discounted','delta_return')]:
   scores=collections.defaultdict(list)
   for x in group:
    if abs(x['delta_q'])>eps and x[key]!=0:
     scores[x['episode'],x['start']].append(int(x['delta_q']*x[key]>0))
   check(abs(statistics.mean(statistics.mean(v) for v in scores.values())-r[field]['estimate'])<1e-8)
def build(root=ROOT):
 t=int(time.time());hashes={}
 def raw(p):
  f=root/p
  force=root.parent/'rsi-task5-force-1218'
  check(not f.is_symlink() and f==f.resolve() and (f.is_relative_to(root) or (force==force.resolve() and f.is_relative_to(force) and f.suffix=='.json')))
  b=f.read_bytes();hashes[str(p)]=hashlib.sha256(b).hexdigest();return b
 def get(p):return json.loads(raw(p))
 b=get('budget.json');w=get('monitor/latest.json')
 check([int(b[k]) for k in ('t0','final','end','gpus','job')]==[1797514091,1797910091,1797924491,3,int('__RSI_JOB_PRIMARY__')])
 raw('plan.json');check(hashes['plan.json']==PLAN)
 ok=live(w,t,b['end'],any((root/n).exists() for n in ['STOP','PAUSE']))
 d=get('decisions/最新.json');verified={};runs={};table={};pairs={};issues=[];cost=0
 for p in sorted((root/'receipts').glob('*.result.json')):
  r=get(p.relative_to(root));cost+=r['seconds']
  if not r['ok']:issues.append(p.name)
 for p in sorted((root/'receipts').glob('*.ok.json')):
  key=p.name[:-8];r=get(p.relative_to(root));name=r['name'];s=r['script']
  check(re.fullmatch('[A-Za-z0-9_]+',name) and re.fullmatch('[A-Za-z0-9_]+[.]py',s))
  check(r['ok'] is True and r['rc']==0 and r['plan']==PLAN and r['key']==key and get('receipts/'+name+'.result.json')==r)
  raw(s);check(hashes[s]==r['sha'])
  spec=r['spec'];expect=spec.get('expect','').replace('{name}',name)
  if expect:raw(expect)
  verified[key]=dict(name=name,seconds=r['seconds'],script=s,sha=r['sha'])
  if s!='qtrain.py':continue
  seed,arm,end=spec['seed'],spec['arm'],spec['end'];f='runs/'+name+'/'
  done=get(f+'完成.json');logs=raw(f+'更新.jsonl').splitlines()
  check(done['更新']==len(logs)==end and done['训练种子']==seed and done['组']==name)
  for n in (64,130,260,520):
   if n>end:continue
   z=get(f+f'评估-{n:03}.json');check(z['训练种子']==seed and z['组']==name)
   a=trials(z,n);idx=(seed,n,arm)
   # Never pool two endpoints as independent trials. Retain the longer complete run.
   if idx not in runs or runs[idx][0]<end:runs[idx]=(end,a,name)
 for (seed,n,arm),(_,a,name) in sorted(runs.items()):
  table[f'{seed}/{n}/{arm}']=[name,*count(a)]
  for ctrl in ('B','R','R2','P'):
   if ctrl==arm or (seed,n,ctrl) not in runs:continue
   other=runs[seed,n,ctrl][1]
   pairs.setdefault(f'{n}/{arm}-{ctrl}',{})[seed]=(a,other)
 paired={k:{str(seed):pair(*ab) for seed,ab in v.items()} for k,v in pairs.items()}
 cis={k:cluster([v[i] for i in (142,242)]) for k,v in pairs.items() if 142 in v and 242 in v}
 x=get('decisions/验收.json')
 lines=['# Q72 研究报告',f"北京时间 {stamp(t)}。服务器巡检 {w['at']}，状态 {w['state']}，调度持锁 {w['held']}。实时核查有效 {ok}。",
 f"截止 {stamp(b['end'])}，剩余 {max(0,b['end']-t)} 秒。双卡切换后 RSI 限 0、1 号卡，作业三卡容量不计为训练实耗。已结束尝试合计 {cost:.1f} 秒，含失败，不含当前运行。",
 f"成功回执 {len(verified)} 份，失败尝试 {issues}。仅统计有完整回执的训练组。调度退出不能证明 GPU 资源已释放。",
 f"固定池筛查 {x['可做固定池筛查']}，跨进程续训 {x['可跨进程接续固定池']}，在线轮转 {x['可轮转在线']}。{x['建议']}",
 '## 1 同状态执行排序']
 if {'007_scores','008_masks','009_branch'}<=verified.keys():
  br=get('qscore_branch.json');data=get('qscore_pairs.json');m=get('qmasks.json');a=get('qscore_audit.json')
  raw('qscore.json');raw('qmask.py');raw('qscore_branch.py')
  check(hashes['qscore_pairs.json']==br['pair_sha'] and hashes['qscore.json']==br['train_sha']==a['blocks_sha']==m['score_sha'])
  check(m['plan_sha']==PLAN and hashes['qmask.py']==m['code_sha'] and br['contract']==a['contract'] and br['script_sha']==hashes['qscore_branch.py'])
  audit_pairs(data,br,br['eps'])
  for k,label in [('main','主分析'),('extra','独立列示的加测')]:
   v=br[k]
   lines.append(f"{label}共 {v['blocks']} 块、{v['pairs']} 对、{v['clusters']} 个初态。替代独胜 {v['alternative_only']}，原动作独胜 {v['recorded_only']}，方向命中 {v['correct_discordant']}/{v['direction_discordant']['pairs']}。")
   for field,title in [('direction_discordant','成败方向'),('direction_discounted','折扣回报方向'),('completion_delta_if_both','共同成功时完成步差')]:
    z=v[field];lines.append(f"{title}按块等权 {z['estimate']:.4f}，初态聚类95%区间 [{z['ci95'][0]:.4f}, {z['ci95'][1]:.4f}]。")
  lines.extend([br['note'],'成败命中区间覆盖 0.5，折扣回报方向存在信号。不能据此认定 BC 有增益。'])
  u=m['summary'];lines.append(f"评分 {a['n']} 块，正曝光 {u['正曝光可评分块数']} 块。配平 {u['配平层数']}/{u['总层数']} 层，屏蔽 {u['每轮屏蔽曝光数']}/{u['可评分曝光']}，剂量 {u['实际剂量']:.2%}。R 与 L 曝光重合 {u['分组']['R']['与低分重合']['重合比例']:.2%}。")
 else:lines.append('评分、遮罩或分支回执未齐。')
 lines+=['## 2 固定池的 BC 净收益','筛查种子 42，复核种子 142、242。仅使用同期进程内结果。每行依次为组名、成功、未入屉、入屉后未完成、超时，每点 30 局。']
 for k,v in table.items():lines.append(f'- {k} {v}')
 if not table:lines.append('暂无完成组，不判断低分屏蔽获益或高分屏蔽损害。')
 lines.append('配对按检查点和实验减对照列独胜、独负、共同入屉数、入屉步差中位数。')
 for k,v in paired.items():lines.append(f'- {k} {v}')
 for k,v in cis.items():lines.append(f'- {k} 复核两种子按初态聚类，平均净胜百分点与95%区间 {v}。')
 lines+=['## 3 在线效果与恢复','在线需另验成熟状态和受扰结果。没有通过证据时，基础 VLA、完整 EXPO 和在线成本均不下结论。']
 online={}
 for p in sorted((root/'runs').glob('*/qonline-result.json')):
  if p.parent.name not in {v['name'] for v in verified.values()}:continue
  z=get(p.relative_to(root));scores={k:count(trials(dict(get((p.parent/f'qonline-{k}.json').relative_to(root)),局数=30),z['target'])) for k in ['base','expo']}
  online[p.parent.name]=[z,scores];lines.append(f"- {p.parent.name} {scores}，耗时秒 {z['cost']}，新增干预 {z['new_masked']}。")
 lines+=['## 当前边界',f"旧 Q72 规划记录（当前 FORCE 进度另见 cross67） {d['编号']}（{d['时间']}） {d['决策']}" if ok and t<b['final'] else '只作历史核账，不安排新一轮。','本报告不提交队列。']
 return dict(utc=t,live=ok,hashes=hashes,verified=verified,failed_attempts=issues,table=table,paired=paired,cluster=cis,online=online,markdown='\n\n'.join(lines)+'\n')
def main():
 os.umask(0o077)
 z=build();dest=ROOT/'monitor'/'q72-reports'
 check(dest.resolve().is_relative_to(ROOT) and not dest.is_symlink())
 dest.mkdir(exist_ok=True)
 for ext,data in [('md',z['markdown']),('json',json.dumps(z,ensure_ascii=False,allow_nan=False))]:
  p=dest/f"{z['utc']}.{ext}"
  with p.open('x') as f:f.write(data)
 print('Q72 report',z['utc'],len(z['verified']),flush=True)
if __name__=='__main__':main()
