"""按初态配对留出结果。生成相邻测点、训练起点、早期更新和冻结策略的逐初态变化表。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from 整理曲线 import ROOT,write_csv

def grouped(data=ROOT):
    rows=defaultdict(dict)
    for v in csv.DictReader((data/'留出评估逐局.csv').open(encoding='utf-8-sig')):
        key=(v['时点'],v['策略'])
        i=int(v['初态'])
        assert i not in rows[key]
        rows[key][i]=int(v['整任务成功'])
    assert all(sorted(r)==list(range(20,50)) and set(r.values())<={0,1} for r in rows.values())
    return {key:{i for i,ok in v.items() if ok} for key,v in rows.items()}

def build(data=ROOT):
    d=grouped(data)
    order=[k for k,mode in d if mode=='expo']
    series=[]
    for i,t in enumerate(order):
        scores=d[t,'expo']
        refs=[(t,'base')]
        if i>0:refs.append((order[i-1],'expo'))
        refs.extend((k,'expo') for k in ['U000','U032','E180','E180R'] if k in order[:i])
        if t=='E300':refs.append(('E240','expo'))
        for k,mode in dict.fromkeys(refs):
            a=d[k,mode]
            steady_win=len(scores&a)
            steady_lose=30-len(scores|a)
            gain=scores-a
            loss=a-scores
            assert len(gain)-len(loss)==len(scores)-len(a)
            to_text=lambda x:' '.join(map(str,sorted(x))) if x else '无'
            series.append([t,k,'冻结 VLA 首候选' if mode=='base' else '完整 EXPO',len(scores),len(a),
                           steady_win,steady_lose,len(gain),len(loss),len(scores)-len(a),
                           to_text(gain),to_text(loss)])
    write_csv('同一初态前后对比','本次完整EXPO,对照时点,对照策略,本次成功,对照成功,两次成功,两次失败,转成功,转失败,净变化局数,转成功初态,转失败初态',series,data)
    print('时点',len(order),'比较',len(series))
    for row in series:
        if row[0]==order[-1]:print(row[:10])
if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-dir', type=Path, default=ROOT, help='已用整理曲线生成逐局 CSV 的目录')
    args = cli.parse_args()
    build(args.data_dir)
