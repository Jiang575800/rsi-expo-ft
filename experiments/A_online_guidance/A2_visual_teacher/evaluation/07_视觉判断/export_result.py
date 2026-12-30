"""将云端完整结果、客户端回执和旧对照交叉核对，输出不含凭据和外部请求 ID 的中文记录。"""
from bridge import WORK,HERE,score,download
from teacher import _atomic,_read,require,digest,request,MODEL
import os,io,subprocess,json,sys,csv,zipfile,statistics
from collections import Counter
def process(decisions_only=False):
    os.umask(0o077)
    out=HERE/'回执'
    raw=download('verdicts.json' if decisions_only else 'summary.json')
    rows=json.loads(raw)
    controls=score.load_controls()
    old={v['init']:v for v in _read(WORK/'controls.json')}
    require(controls==score.load_controls(HERE/'baseline.csv'),'旧配对变更')
    require(len(rows)==30 and [r['init'] for r in rows]==list(range(20,50)),'不满 30 局')
    if not decisions_only:score.score(rows,controls)
    events=[];calls=[];matches=Counter()
    for row in rows:
        i,t=row['init'],row['cut']
        a=old[i]
        v=_read(WORK/'verdict'/f'{i}.json')
        require(all(row[k]==val for k,val in v.items()),'回传判断有变化')
        n=(t if t else controls[i]['a_end']-1)//5
        require(n==v['calls'] and len(list((WORK/'answers'/str(i)).glob('*.json')))==n,'询问不连续或切后仍询问')
        labels=[];logs=[]
        zpath=WORK/'obs'/f'{i}.zip'
        require(digest(zpath.read_bytes())==row['observations'],'观测包变化')
        with zipfile.ZipFile(zpath) as z:
            for at in range(5,5*n+1,5):
                r=_read(WORK/'answers'/str(i)/f'{at:03}.json')
                frames=[z.read(f'{j}.png') for j in range(at-4,at+1)]
                q=request(frames)
                require(r['images']==list(map(digest,frames)) and
                        r['request_sha']==digest(json.dumps(q,sort_keys=True).encode()) and
                        r['model']==MODEL and r['effort']=='low' and
                        r['init']==i and r['t']==at,'请求输入或哈希不符')
                label=r['choice']
                require((label=='CLOSED')==(at==t),'非首次切点')
                labels.append(label);logs.append(r)
                window=a['states'][at-5:at]
                truth='已关稳' if window=='11111' else '未关稳'
                matches[truth,label]+=1
                u=r.get('usage') or {}
                events.append(dict(布局=i,判断步=at,回复=label,实际模型=r.get('actual_model'),推理档=r['effort'],
                     关闭状态序列='步'+window,核验=truth,秒=r['seconds'],输入用量=u.get('input_tokens'),
                     输出用量=u.get('output_tokens'),问题摘要=r['request_sha'],异常=r.get('error','')))
        require(labels==row['labels'] and digest(json.dumps(logs,sort_keys=True).encode())==row['receipt_sha'],'实际回执摘要不符')
        calls.extend(logs)
    if decisions_only:
        import collections
        counts=collections.Counter()
        stream=io.StringIO(newline='')
        w=csv.writer(stream)
        w.writerow(['布局','S关稳步','G切令步','切令时机','切换时物理状态','询问','失败','切点来源'])
        for r in rows:
            i=r['init'];t=r['cut'];s=controls[i]['s_cut']
            labels=old[i]['states'][t-5:t] if t else ''
            state='未切' if not t else '连续5步关稳' if labels=='11111' else '关闭不足5步' if labels[-1]=='1' else '仍未关闭'
            when=score.timing(t,s)
            origin=next((k for k in 'ASM' if old[i]['arms'][k]['cut']==t),'新分支')
            w.writerow([i,s,t,when,state,r['calls'],r['errors'],origin])
            counts[state]+=1
        require(all(x.get('actual_model')==MODEL for x in calls),'模型检查未通过')
        _atomic(out/'切令核对.csv',stream.getvalue().encode('utf-8-sig'))
        _atomic(out/'verdicts.json',raw)
        print(counts,matches)
        return
    _atomic(out/'summary.json',raw)
    subprocess.run([sys.executable,'-B',str(HERE/'score.py'),str(out/'summary.json'),'--controls',
                    str(HERE/'baseline.csv'),'--out',str(out)],check=True)
    for name in ['逐局.csv','统计.json','结果.md']:
        require((out/name).read_bytes()==download('report/'+name),'云端统计与本地不一致')
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(events[0]))
    writer.writeheader();writer.writerows(events)
    _atomic(out/'逐次判断.csv',buf.getvalue().encode('utf-8-sig'))
    usage=dict(训练初态联调另计=1,正式调用次数=len(calls),失败次数=sum(x['choice'] is None for x in calls),
               实际返回模型=dict(Counter(x.get('actual_model') for x in calls)),推理档='low',
               分支来源=dict(Counter(x['source'] for x in rows)),
               物理状态与判定={k+'_'+str(m):n for (k,m),n in matches.items()},
               输入词元=sum(r['input_tokens'] for r in rows),输出词元=sum(r['output_tokens'] for r in rows),
               平均请求秒数=round(statistics.mean(r['seconds'] for r in calls),3),
               中位请求秒数=round(statistics.median(r['seconds'] for r in calls),3),
               P95请求秒数=round(statistics.quantiles([r['seconds'] for r in calls],n=20)[-1],3))
    _atomic(out/'接口核验.json',usage)
    print(usage)
if __name__=='__main__':process()
