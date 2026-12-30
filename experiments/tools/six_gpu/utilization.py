"""记录实际 GPU 活动率采样。区分训练、推理和等待，不用显存占用替代计算负载。"""
import json, statistics as st,time,csv,io,sys
from pathlib import Path
root=Path(__file__).resolve().parent
dest=root/'scores'
def recs(file,key):
 x=[json.loads(s) for s in file.read_text().splitlines() if s.endswith('}')]
 return {v[key]:v for v in x}
def stamp(t):return time.strftime('%F %T',time.localtime(t))
w=recs(root/'w1.jsonl','t')
b=recs(root/'demo/history.jsonl','now')
b={k:v for k,v in b.items() if k>=1798557144}
def write(data,name,cols):
 out=io.StringIO()
 writer=csv.writer(out)
 writer.writerow(['北京时间','GPU0活动率','GPU1活动率','GPU2活动率','GPU0显存MiB','GPU1显存MiB','GPU2显存MiB'])
 load=[]
 for t,r in sorted(data.items()):
    us,mem=cols(r)
    assert len(us)==3 and all(0<=x<=100 for x in us)
    writer.writerow([stamp(t),*us,*mem])
    load.append(us)
 (dest/f'{name}显卡采样.csv').write_bytes(out.getvalue().encode('utf-8-sig'))
 ts=sorted(data)
 diffs=[b-a for a,b in zip(ts,ts[1:])]
 return dict(最早=stamp(min(ts)),最晚=stamp(max(ts)),采样次数=len(ts),典型间隔秒=round(st.median(diffs),2),最长间隔秒=round(max(diffs),2),各卡平均活动率=[round(st.mean(x),1) for x in zip(*load)],三卡均高于九成的样本数=sum(min(row)>=90 for row in load))
stats={'任务5':write(w,'任务5',lambda s:([int(row[2]) for row in s['g']],[int(row[1]) for row in s['g']])),
       '任务1':write(b,'任务1',lambda s:([int(row[3]) for row in s['devices']],[int(row[2]) for row in s['devices']]))}
print(stats)
(dest/'显卡活动率.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
