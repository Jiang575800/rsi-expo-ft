"""仅读取已封存的 GPT 标签和历史配对，报告首切情况，不填补未知结果。"""
from teacher import WORK,_read
from collections import Counter
from statistics import mean
def get():
    x={r['init']:r for r in _read(WORK/'controls.json')}
    recs=[_read(p) for p in (WORK/'answers').glob('*/*.json') if p.parent.name!='11']
    v=sorted([_read(p) for p in (WORK/'verdict').glob('*.json')],key=lambda r:r['init'])
    print('已判完',len(v),'已取回',len(list((WORK/'obs').glob('*.zip'))),'已询问',len(recs),
          Counter(r['choice'] for r in recs),'平均秒',round(mean(r['seconds'] for r in recs),1) if recs else 0)
    buckets=Counter();sources=Counter()
    print('布局 S G 物理状态 轨迹')
    for r in v:
        i,t=r['init'],r['cut']
        arms=x[i]['arms'];s=arms['S']['cut']
        timing=('均不切' if not s else '漏切') if not t else ('S未切' if not s else '早' if t<s else '晚' if t>s else '同步')
        state=x[i]['states'][t-5:t] if t else '-'
        source=next((k for k in 'ASM' if arms[k]['cut']==t),'新')
        print(i,s,t,state,source)
        buckets[timing]+=1;sources[source]+=1
    print(dict(buckets),dict(sources))
if __name__=='__main__':get()
