"""从独立的推理权重归档和补测逐局凭据重算配对。"""
from pathlib import Path
import json, numpy as np,sys
w=Path(__file__).resolve().parent
file=max((w/'evidence').glob('补测*.json'),key=lambda p:p.stat().st_mtime)
d=json.loads(file.read_bytes())
def meta(label):
    with np.load(w/'weights'/(label+'.npz'),allow_pickle=False) as z:
        return json.loads(str(z['metadata']))
common=meta('U000')
refs={}
for k,x in d['推理权重核验'].items():
    g,label=k[:-5].split('-')[-2:]
    tag={'C000':'U000','A060':'A060','C060':'E060','C180':'E180'}[label]
    v=meta(tag)
    assert x['模型']==v['eval']['proof']['full']
    assert x['保存位置']==v['source']
    tensors=x['推理权重']
    assert refs.setdefault(label,tensors)==tensors and len(tensors)==228
    for name,t in {**{a:t for a,t in common['tensors'].items() if a.startswith('actor_params.')},**v['tensors']}.items():
        assert tensors[name]==[t['dtype'],t['shape'],t['sha256']]
    print(k,'全部推理参数与断点一致，另核对冻结 LoRA 和归档可变参数，完整状态同指纹',x['模型']==x['恢复完整状态'])
print('分片',d['退出']['codes'],len(d['逐局']))
for s in (1042,2042,3042):
 for a,b in [('A060','C060'),('C000','C060'),('C000','C180'),('C060','C180')]:
    def extract(l):return {x['初态']:int(x['整任务成功']) for x in d['逐局'] if x['组']==l and x['动作种子']==s}
    l,r=extract(a),extract(b)
    init=set(l)&set(r)
    if not init:continue
    e=d['汇总']['分种子'][str(s)]['按相同初态配对'][a+'→'+b]
    assert set(e['配对初态'])==init and sum(r[k]-l[k] for k in init)==e['相同初态净增']
    print(s,a,b,len(init),sum(l[k] for k in init),sum(r[k] for k in init),e['转成功'],e['转失败'])
