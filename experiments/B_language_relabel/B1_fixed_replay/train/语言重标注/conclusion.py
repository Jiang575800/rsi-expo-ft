"""对已通过逐局验收的三个种子生成中文结论。仅使用最后一份成组结果。"""
from pathlib import Path
from audit import require
import json


def render(report):
    rows = report['逐训练种子']
    require(report['评测局数']==1500 and set(rows)=={'621','622','623'}, '只接受三种子完整结果')
    comparisons=report['逐对比']
    cb,ca,c0 = [comparisons['relabel - '+other] for other in ('replay','main','base')]
    better=all(v>0 for v in cb['分训练种子百分点']) and cb['布局区间'][0]>0
    if better and min(ca['布局区间'][0],c0['布局区间'][0])>0:
        decision='本轮支持子命令监督带来额外收益，且撤掉教师后超过主示范组和冻结起点。'
    elif better:
        decision='本轮支持子命令相对等量主令回放的额外收益。尚不能确认同时超过主示范组和冻结起点。'
    elif cb['布局区间'][1]<0:
        decision='本轮子命令监督相对等量主令回放呈负向差异。'
    else:
        decision='本轮未达到事先设定的重标注稳定正向标准。'
    lines=['# 任务 1 事后重标注撤教师终测','',decision,'',
           '## 各训练种子只听主命令的成功局数','',
           '| 训练种子 | 冻结起点 | A 主示范 | B 主令回放 | C 重标注 |',
           '| --- | ---: | ---: | ---: | ---: |']
    for seed in sorted(rows):
        cols=[rows[seed][k] for k in ('base','main','replay','relabel')]
        require(all(c['总数']==150 for c in cols),'单臂数量不齐')
        lines.append('| '+seed+' | '+' | '.join(str(c['成功'])+'/150' for c in cols)+' |')
    lines.extend(['','## 成对比较','','| 对比 | 救回 | 损失 | 净增百分点 | 按布局重采样的 95% 区间 |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for key,name in [('relabel - replay','C 对 B'),('relabel - main','C 对 A'),('relabel - base','C 对冻结起点'),('replay - main','B 对 A')]:
        d=comparisons[key]
        lo,hi=d['布局区间']
        lines.append(f"| {name} | {d['救回']} | {d['损失']} | {d['净增百分点']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines+=['','同一批冻结起点 150 局供三个训练种子共用。每项差值有 450 个配对观察，包含重复布局。区间只反映当前训练种子下 30 个布局的波动。','',
            'C 对 B 检验相同动作换标签的贡献。C 对 A 和冻结起点检验自主净收益。只使用全程主令采集的按序成功片段，未检验真实教师新增经验与失败片段的训练价值。','']
    return '\n'.join(lines)


if __name__=='__main__':
    root=Path('.')
    result=render(json.loads((root/'verified-623.json').read_bytes()))
    page=root/'撤教师终测.md'
    if page.exists():
        require(page.read_text()==result,'发现不同的结果，未覆盖')
    else:
        with page.open('x') as f:f.write(result)
    print(result)
