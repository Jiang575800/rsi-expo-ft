"""校验两类提示回执、有效 C 前缀与云端已确认的脚本摘要。仅上传不带密钥的调用号及用量索引。"""
from pathlib import Path
import hashlib,json,sys,time,os
from collections import Counter
import deploy_local as deploy
from sparse import _atomic,schedule,ENTRY
W=Path.home()/'.codex/rsi-results/rsi-guide-single-1221'
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def audit():
    attempts=[];info=[];total=Counter()
    answers={p.stem:json.loads(p.read_bytes()) for p in (W/'answers').glob('*.json')}
    assert len(answers)==104
    for folder in [W,W/'stage']:
        panel=json.loads((folder/'panel.json').read_bytes())
        success={r['decision']['call']:r['decision'] for r in panel['answers']}
        assert len(success)==24
        if folder==W:
            for k,rows in answers.items():
                data=json.loads((W/'obs'/k/'complete.json').read_bytes())
                assert [r['step'] for r in rows]==data['checks'][:len(rows)]
                assert all(r['choice']=='MAIN' for r in rows[:-1])
                assert len(rows)==len(data['checks']) or rows[-1]['choice']=='PUT'
                for r in rows:
                    assert r['model']=='gpt-6.2-sol' and r['effort']=='low' and r['status']=='completed'
                    assert r['call'] not in success
                    success[r['call']]=r
        records=[json.loads(line) for line in (folder/'Sol请求.jsonl').read_bytes().splitlines()]
        for r in records:
            if r['status']=='completed':assert success[r['call']]==r
            if r['status']=='failed':attempts.append([int(folder!=W),r['call'],r['error'],r['time'],r['request_hash']])
        n=Counter(r['status'] for r in records)
        assert n['pending']==n['completed']+n['failed'] and n['completed']==len(success)
        n.update(输入token=sum(r.get('input_tokens',0) for r in records),输出token=sum(r.get('output_tokens',0) for r in records))
        total.update(n);info.append(dict(n))
    val=dict(决策摘要=digest(answers),合计=dict(total),两套账本=info,失败尝试=attempts,
             场景数=len(answers),按动作种子场景数=dict(Counter(k.split('-')[1] for k in answers)),
             有效前缀决策=sum(map(len,answers.values())),预采次数含未抵达的训练初态=True,
             每种子选放碗=dict(Counter(k.split('-')[1] for k,v in answers.items() if v and v[-1]['choice']=='PUT')))
    print(val['合计'],val['决策摘要'],val['每种子选放碗'],flush=True)
    _atomic(W/'receipt_index.json',val)
    return val
CLOUD="""
from pathlib import Path
import json,hashlib,time
r=Path('/trisol/output/rsi-guide-single-1221')
ref=json.loads((r/'control/receipt_index.json').read_bytes())
db={}
for location in ('pending','decisions'):
 for p in (r/location).glob('pack*.json'):
  for k,v in json.loads(p.read_bytes()).items():assert db.setdefault(k,v)==v
assert hashlib.sha256(json.dumps(db,sort_keys=True).encode()).hexdigest()==ref['决策摘要']
assert len(db)==104
rows=[]
for n,f in enumerate(('panel.json','stage_panel.json')):
 data=json.loads((r/'control'/f).read_bytes())
 ans=[x['decision'] for x in data['answers']]
 if n==0:ans+=[x for v in db.values() for x in v]
 by_id={a['call']:a for a in ans}
 for x,c,err,t,h in ref['失败尝试']:
  if x==n:by_id[c]=dict(status='failed',call=c,error=err,time=t,request_hash=h)
 assert sorted(by_id)==list(range(1,ref['两套账本'][n]['pending']+1))
 for code,rec in sorted(by_id.items()):
  uid=('phase-' if n else 'strict-')+str(code)
  rows.extend([dict(status='pending',call=uid),dict(rec,call=uid)])
assert len(rows)==2*ref['合计']['pending']
body=''.join(json.dumps(a,ensure_ascii=False)+'\\n' for a in rows)
dest=r/'trials/Sol请求.jsonl'
if not dest.exists():
 with dest.open('x') as f:f.write(body)
assert dest.read_text()==body
print('verified',len(db),len(rows)//2,ref['决策摘要'])
"""
if __name__=='__main__':
    os.umask(0o077)
    while len(list((W/'answers').glob('*.json')))<104 and time.time()<1797863100:time.sleep(5)
    ref=audit()
    while sum(len(json.loads(p.read_bytes())['names']) for p in (W/'sent').glob('*.ok'))<104 and time.time()<1797863300:time.sleep(5)
    deploy.folder='control'
    deploy.upload(W/'receipt_index.json')
    print(deploy.run(CLOUD))
