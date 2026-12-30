"""将真实教师证据单独保存在本机私有的模型归档目录，笔记中只存配对结果。"""
from pathlib import Path
import json,os,zipfile,hashlib,re,collections,time
os.umask(0o077)
root=Path(__file__).resolve().parent
src=root/'demo/runs'
def digest(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
out=Path.home()/'.codex/rsi-results/六卡在线对照-20261229'/'任务1'
assert out.resolve()==out
globalids=set()
receipts={}
for name in ('dyn621on','dyn621off','dyn622on','dyn622off'):
 d=src/name; meta=read(d/'checked.json')
 dest=out/name/'教师与输入.zip'
 assert meta['archive']==digest(out/name/'verified.zip')
 inputs=list(d.glob('g[0-9][0-9]-*.zip'))+list(d.glob('r[0-9][0-9].zip'))
 assert len(inputs)==meta['guides']+(meta['train']['completed_episodes'] if name.endswith('on') else 0)
 calls=list((d/'calls').glob('*/*.json'))
 ids={read(f)['thread_id'] for f in calls}
 assert len(ids)==len(calls)==meta['distinct']
 globalids.update(ids)
 for f in inputs:
    a=d/('answer-'+f.stem+'.json')
    assert read(a)['input']==digest(f)
 files=sorted(inputs+calls+list((d/'shared').glob('*.json'))+list(d.glob('answer-*.json'))+[d/n for n in ('weights.json','trained.json','spec.json','run1-init.json','plan.json')])
 if not dest.exists():
    with zipfile.ZipFile(dest,'x') as z:
        for p in files:
            if p.suffix=='.json':
                assert not re.search(rb'(?i)"(?:password|secret|api_key|authorization|refresh_token|access_token)"\s*:',p.read_bytes())
            z.write(p,str(p.relative_to(d)),compress_type=zipfile.ZIP_DEFLATED if p.suffix=='.json' else zipfile.ZIP_STORED)
 with zipfile.ZipFile(dest) as z:
    assert not z.testzip()
    assert all(hashlib.sha256(z.read(str(p.relative_to(d)))).hexdigest()==digest(p) for p in files)
 receipts[name]=dict(选令=meta['guides'],原始输入=len(inputs),回执=len(ids),字节数=dest.stat().st_size,归档摘要=digest(dest))
 print(name,receipts[name],flush=True)
receipts['跨分组不同教师回执']=len(globalids)
print('去重',len(globalids))
s=json.dumps(receipts,ensure_ascii=False,indent=2).encode()
target=out/'教师回执清单.json'
if target.exists():assert target.read_bytes()==s
else:
 with target.open('xb') as f:f.write(s)
