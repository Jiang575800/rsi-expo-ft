"""在有 OpenAI 服务的客户端对三张真实观察图选令。仅回传去标识的选令回执。"""
import os,sys,time,random,json,csv,hashlib,concurrent.futures as cf
from pathlib import Path
from curl_sol import local_teacher
from panel import _frames
from sparse import _atomic, ENTRY
HERE=Path(__file__).resolve().parent
WORK=Path.home()/'.codex/rsi-results/rsi-guide-single-1221'
RAW=HERE.parents[3]/'raw/data/RSI停滞现场2026-12-20/原现场'
def panel_one(k):
 frames,file_hash=_frames(RAW/(k+'.png'))
 resp=teacher.ask(*map(int,k.split('-')),'entry',frames)
 return dict(candidate=k,digest=file_hash,decision=resp)
def run_panel():
 rows=list(csv.DictReader((HERE.parent/'在线引导复判-20261221/复判与分支逐例对照.csv').open(encoding='utf-8-sig')))
 idx={r['编号']:r for r in rows}
 assert len(idx)==24
 keys=sorted(idx);random.Random(42).shuffle(keys)
 ret=[panel_one(keys[0])]
 print('首个真实回执',ret[0]['decision']['actual_model'],ret[0]['decision']['choice'],flush=True)
 with cf.ThreadPoolExecutor(4) as pool:ret+=list(pool.map(panel_one,keys[1:]))
 for r in ret:
  x=idx[r['candidate']]
  choice=r['decision']['choice']
  r.update(human=x['新指令'],paired=x['原切点双路']=='True')
  if r['paired']:
   r['A']=int(x['A成功']); r['selected']=int(x['B成功']) if choice=='PUT' else r['A']
 counts={name:sum(r['decision']['choice']=='PUT' for r in ret if r['human']==name) for name in ['切到放碗','保持主命令']}
 paired=[r for r in ret if r['paired']]
 rates=dict(总数=len(ret),分层选放碗=counts,有配对=len(paired),主令=sum(r['A'] for r in paired),选路后=sum(r['selected'] for r in paired),救回=sum(r['selected']>r['A'] for r in paired),损失=sum(r['selected']<r['A'] for r in paired))
 print(rates,teacher.stats(),flush=True)
 _atomic(WORK/'panel.json',dict(summary=rates,answers=ret),update=True)
def judge(d):
 meta=json.loads((d/'complete.json').read_bytes())
 res=[]
 for t in meta['checks']:
  frames=[(d/f'{t-k}.png').read_bytes() for k in (20,10,0)]
  row=teacher.ask(meta['init'],meta['seed'],t,'entry',frames)
  res.append(row)
  if row['choice']=='PUT':break
 _atomic(WORK/'answers'/(d.name+'.json'),res)
 print(d.name,len(res),res[-1]['choice'] if res else '-',teacher.calls,flush=True)
def main():
 global teacher
 if not os.environ.get('RSI_TEACHER_API_KEY', '').strip():
     raise RuntimeError('未设置 RSI_TEACHER_API_KEY')
 teacher=local_teacher(WORK,529)
 if 'panel' in sys.argv:run_panel()
 if 'follow' in sys.argv:
  todo={}
  with cf.ThreadPoolExecutor(5) as pool:
   while not (WORK/'end').exists() and time.time()<1798030740:
    for d in (WORK/'obs').glob('*'):
     if (d/'complete.json').exists() and d.name not in todo and not (WORK/'answers'/(d.name+'.json')).exists():
      todo[d.name]=pool.submit(judge,d)
    for f in todo.values():
     if f.done():f.result()
    time.sleep(1)
if __name__=='__main__':
 os.umask(0o077)
 main()
