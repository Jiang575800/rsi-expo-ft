"""把原 C 组封存数据和逐次保存的续训回执合并，训练与留出分开。"""
from pathlib import Path
import csv
import io
import json
import zipfile
import hashlib

ROOT = Path(__file__).resolve().parent
EXTRA = ROOT/'评估回执'
ZIP = ROOT.parent/'六卡在线对照-20261229/回执/任务5/C-180-33.zip'
ORIGINAL = ('U000','U032','E060','E120','E180')


def write_csv(name, header, rows):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(header.split(','))
    writer.writerows(rows)
    dst = ROOT/(name+'.csv')
    data = stream.getvalue()
    if dst.exists() and not data.startswith(dst.read_text(encoding='utf-8-sig')):
        raise ValueError(f'已有行与待写数据冲突 {name}')
    dst.write_text(data,encoding='utf-8-sig')


def generate():
    points, records, series, slices = [], [], [], []
    with zipfile.ZipFile(ZIP) as z:
        raw=z.read('episodes.jsonl')
        assert hashlib.sha256(raw).hexdigest()=='093d1333d9f19f71f1a1b03899cc241f4f344a8e92e82750bf0ba5d8bda04875'
        ep = [json.loads(x) for x in raw.splitlines()]
        tags = list(ORIGINAL)
        for tag in ('E180R','E210','E240','E270','E300'):
            file=EXTRA/(tag+'.json')
            if not file.is_file():
                break
            tags.append(tag)
        for tag in tags:
            if tag in ORIGINAL:
                c=json.loads(z.read(tag+'/complete.json'))
                val={k:json.loads(z.read(tag+'/qonline-'+k+'.json')) for k in ('base','expo')}
            else:
                val=json.loads((EXTRA/(tag+'.json')).read_text())
                c=val['complete']
                ep.extend(val['training'])
            n=c['episodes']
            assert n<=len(ep) and c['proof']['step']==(ep[n-1]['step'] if n else 0)
            assert c['updates']==c['proof']['updates']==(32 if tag=='U032' else 3*max(0,n-10))
            for mode in ('expo','base'):
                r=val[mode]
                assert r['基础策略']==(mode=='base') and r['更新']==c['updates']
                assert [x['初态'] for x in r['逐局']]==list(range(20,50))
                assert sum(x['整任务成功'] for x in r['逐局'])==r['整任务成功']==c['scores'][mode]
                for x in r['逐局']:
                    records.append([tag,n,c['updates'],mode,x['初态'],int(x['整任务成功']),x['步'],x['入屉'],x['关屉']])
            if tag!='E180R':
                points.append([tag,n,c['updates'],c['proof']['step'],c['scores']['expo'],30,c['scores']['base']])
        if (EXTRA/'续训进度.json').exists():
            live=json.loads((EXTRA/'续训进度.json').read_bytes())
            for row in live:
                n=row['completed_episodes']
                if n<=len(ep):
                    assert all(row[k]==ep[n-1][k] for k in row)
                else:
                    assert n==len(ep)+1
                    ep.append(row)
    wins = 0
    for n,r in enumerate(ep,1):
        wins+=int(r['success'])
        assert r['complete'] and r['completed_episodes']==n and type(r['success']) is bool
        assert r['online_successes']==wins and r['updates']==3*max(0,n-10)
        assert r['step']==(ep[n-2]['step'] if n>1 else 0)+r['steps'] and 1<=r['steps']<=200
        s = sum(y['success'] for y in ep[n-30:n]) if n>=30 else ''
        series.append([n,r['step'],r['updates'],int(r['success']),wins,s,f'{s/30:.2%}' if n>=30 else ''])
        if n%30==0:
            slices.append([n-29,n,s,30,f'{s/30:.2%}',r['step'],r['updates']])
    write_csv('训练逐局','训练局数,环境步,外层更新,本局成功,累计成功,最近30局成功,最近30局成功率',series)
    write_csv('每30局训练汇总','开始局,结束局,成功局数,训练局数,成功率,累计环境步,累计外层更新',slices)
    write_csv('学习曲线','时点,训练局数,外层更新,环境步,EXPO成功,评估局数,VLA成功',points)
    write_csv('留出评估逐局','时点,训练局数,外层更新,策略,初态,整任务成功,步数,入屉步,关屉步',records)
    print('训练',series[-1],'评估',points[-1],'留出记录',len(records))


if __name__=='__main__':
    generate()
