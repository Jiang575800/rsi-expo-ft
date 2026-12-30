"""只读取回任务 1 早期采集的动作、阶段证据及状态指纹。仅使用指定任务原始回执，不取教师请求。"""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '在线引导单卡-20261221'))
from deploy_local import run, root

QUERY = """
from pathlib import Path
import hashlib, json, base64, zlib
data = []
for p in sorted((Path(root) / 'trials' / f'early-{seed}' / 'episodes').glob('*-[AC].json')):
    if p.stem[-1] != arm or not low <= int(p.stem.split('-')[0]) < high:
        continue
    raw = p.read_bytes()
    d = json.loads(raw)
    item = {k:d[k] for k in ('arm','seed','init','step','success','cap','end','start','put_steps','cut')}
    item.update(path=str(p.relative_to(root)), sha256=hashlib.sha256(raw).hexdigest(),
                index=d['event']['index'], stage=d['event']['stage'],
                policy_seed=d['event']['policy_seed'], initial=[d['origin'][k] for k in ('closed','placed')])
    item['rows'] = [{k:v[k] for k in ('step','action','state','prompt','closed','placed','double_contact','contact')}
                    for v in d['rows']]
    data.append(item)
raw = json.dumps(data, sort_keys=True, separators=(',',':')).encode()
print('AUDIT',hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode())
"""


def part(seed, arm, low, high):
    lines = run(f'root={root!r}\nseed={seed}\narm={arm!r}\nlow={low}\nhigh={high}\n' + QUERY).splitlines()
    _, digest, encoded = next(line for line in lines if line.startswith('AUDIT ')).split()
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    data = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != digest or not data or any(
            d['stage'] != 'early' or d['init'] not in range(14) or d['seed'] != seed for d in data):
        raise ValueError('传输校验或初态检查失败')
    return data


def fetch(seed, output):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as pool:
        chunks = [pool.submit(part, seed, arm, low, low+6)
                  for arm in ('A','C') for low in (0,6)]
    data = [d for chunk in chunks for d in chunk.result()]
    if any(sum(d['step'] for d in data if d['arm'] == a) != 2200 for a in 'AC'):
        raise ValueError('采集步数不完整')
    raw = json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = output / f'early-{seed}.json.gz'
    archive = gzip.compress(raw, mtime=0)
    if path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise ValueError(f'本地已有不同记录 {path.name}')
    else:
        with path.open('xb') as f:
            f.write(archive)
    print(path.name, digest, len(data), flush=True)


if __name__ == '__main__':
    for seed in (342, 442, 542):
        fetch(seed, HERE)
