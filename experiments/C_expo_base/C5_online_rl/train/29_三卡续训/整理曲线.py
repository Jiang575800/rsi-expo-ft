"""把原 C 组封存数据和逐次保存的续训回执合并，训练与留出分开。"""
import argparse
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


def write_csv(name, header, rows, output=ROOT):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(header.split(','))
    writer.writerows(rows)
    dst = output/(name+'.csv')
    data = stream.getvalue()
    if dst.exists() and not data.startswith(dst.read_text(encoding='utf-8-sig')):
        raise ValueError(f'已有行与待写数据冲突 {name}')
    dst.write_text(data,encoding='utf-8-sig')


def generate(archive=ZIP, receipts=EXTRA, output=ROOT):
    """只读取外部归档和回执，输出包括逐局明细。公开时只取汇总表。"""
    if not archive.is_file():
        raise FileNotFoundError("请用 --archive 指定本地原训练归档。")
    if not receipts.is_dir() and receipts != EXTRA:
        raise NotADirectoryError("请用 --receipts 指定已有的续训回执目录。")
    output.mkdir(parents=True, exist_ok=True)
    points, records, series, slices, combined = [], [], [], [], []
    with zipfile.ZipFile(archive) as z:
        raw=z.read('episodes.jsonl')
        assert hashlib.sha256(raw).hexdigest()=='093d1333d9f19f71f1a1b03899cc241f4f344a8e92e82750bf0ba5d8bda04875'
        ep = [json.loads(x) for x in raw.splitlines()]
        tags = list(ORIGINAL)
        for tag in ('E180R','E210','E240','E270','E300'):
            file=receipts/(tag+'.json')
            if not file.is_file():
                break
            tags.append(tag)
        for tag in tags:
            if tag in ORIGINAL:
                c=json.loads(z.read(tag+'/complete.json'))
                val={k:json.loads(z.read(tag+'/qonline-'+k+'.json')) for k in ('base','expo')}
            else:
                val=json.loads((receipts/(tag+'.json')).read_text())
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
            window=sum(x['success'] for x in ep[n-30:n]) if n >= 30 and tag != 'E180R' else ''
            group = '原训练' if tag in ORIGINAL else ('重载复测' if tag=='E180R' else '续训')
            score=c['scores']['expo']
            combined.append([tag,group,n,c['updates'],c['proof']['step'],window,
                f'{window/30:.2%}' if window!='' else '',score,30,f'{score/30:.2%}',c['scores']['base']])
        if (receipts/'续训进度.json').exists():
            live=json.loads((receipts/'续训进度.json').read_bytes())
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
    # 原驱动收尾用另一评估种子，仅有完整策略的结果。附测不计入主评折线。
    extra_test = receipts / 'E300附加842.json'
    if extra_test.is_file() and tags[-1] == 'E300':
        summary = json.loads(extra_test.read_bytes())
        assert summary['训练局数'] == 300 and summary['主测种子'] == 42
        assert summary['附测种子'] == 842 and summary['无教师']
        assert summary['主评成功'] == combined[-1][7]
        assert sorted(r['初态'] for r in summary['逐局']) == list(range(20, 50))
        wins842 = sum(r['成功'] for r in summary['逐局'])
        assert wins842 == summary['附测成功']
        combined.append(['E300A', '同权重附测', 300, *combined[-1][3:5],
                         '', '', wins842, 30, f'{wins842/30:.2%}', ''])
    for row in combined:
        row.append(842 if row[0] == 'E300A' else 42)
    write_csv('训练逐局','训练局数,环境步,外层更新,本局成功,累计成功,最近30局成功,最近30局成功率',series,output)
    write_csv('每30局训练汇总','开始局,结束局,成功局数,训练局数,成功率,累计环境步,累计外层更新',slices,output)
    write_csv('学习曲线','时点,训练局数,外层更新,环境步,EXPO成功,评估局数,VLA成功',points,output)
    write_csv('留出评估逐局','时点,训练局数,外层更新,策略,初态,整任务成功,步数,入屉步,关屉步',records,output)
    write_csv('训练与留出汇总','时点,阶段,训练局数,外层更新,环境步,近30局训练成功,近30局训练成功率,EXPO留出成功,评估局数,EXPO留出成功率,VLA首候选成功,评估种子',combined,output)
    print('训练',series[-1],'评估',points[-1],'留出记录',len(records))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive', type=Path, default=ZIP, help='原训练 180 局归档 ZIP')
    cli.add_argument('--receipts', type=Path, default=EXTRA, help='续训回执目录')
    cli.add_argument('--output-dir', type=Path, default=ROOT, help='本地分析目录，包含逐局明细')
    args = cli.parse_args()
    generate(args.archive, args.receipts, args.output_dir)
