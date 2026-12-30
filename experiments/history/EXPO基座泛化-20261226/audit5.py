"""只读汇总。只比较已写入完成凭据、通过计数校验、30 个评估初态一一匹配的策略。"""
from queue5 import GOALS,read,out,complete
import hashlib,json

def trials(path,goal,arm,base):
    data=read(path)
    if (data['goal']!=goal or data['arm']!=arm or data['split']!='test' or data['seed']!=7042
            or data['teacher_calls'] or bool(data['sft_only'])!=base):
        raise ValueError(f'评估身份不符 {path}')
    rows=data['tasks']['libero90_task_5']['trials']
    if [r['init_id'] for r in rows]!=list(range(20,50)):
        raise ValueError(f'初态不完整 {path}')
    for r in rows:
        final=r['final_stages']
        if bool(r['success'])!=bool(final['in'] and (goal=='5S' or final['close'])):
            raise ValueError(f'终态错误 {path}')
    return rows

def contrast(rows,ref):
    win=[]; loss=[]
    for a,b in zip(rows,ref):
        assert a['init_id']==b['init_id']
        if a['success']!=b['success']:
            (win if a['success'] else loss).append(a['init_id'])
    return {'救回':win,'损失':loss,'净变化百分点':round(100*(len(win)-len(loss))/len(ref),2)}

def audit(goal):
    if not complete(goal,'W'):return '预热与起点评估未完成'
    warm=out(goal,'W')
    origin=read(warm/'warmup.complete.json')
    checks=read(warm/'p-repeat-check.json')
    stats={'起点重复一致':checks['all_identical']}
    policies={'P':trials(warm/'sft-evaluation.json',goal,'W',True),
              'W':trials(warm/'evaluation.json',goal,'W',False)}
    beginnings={}
    for arm in ('F','E','M'):
        if not complete(goal,arm):continue
        folder=out(goal,arm)
        s=read(folder/'training-summary.json')
        updates=s['optimizer_updates']
        demo=s['draw_counts']['demo_bc_used']
        online=s['draw_counts']['online_bc_used']
        if (s['updates']!=260 or updates['editor']!=260 or updates['temperature']!=260
                or updates['critic']!=5200 or updates['actor']!=(0 if arm=='F' else 260)
                or demo+online!=(0 if arm=='F' else 16900) or (arm!='M' and online!=0)
                or s['used_main_windows']!=demo+online or s['used_aux_windows']!=0
                or not 10400<=s['eligible_steps']<10600 or s['budget_cut_steps']!=0
                or read(folder/'pilot.json')['warmup_sha256']!=origin['host_sha256']):
            raise ValueError(f'{goal}-{arm} 预算、预热来源或梯度计数不符')
        start=origin['step']
        starts=[(folder/'checkpoints/buffers'/f'{start+i:012d}.pkl').read_bytes() for i in range(1,6)]
        beginnings[arm]=hashlib.sha256(b''.join(starts)).hexdigest()
        stats[arm]={'实际专家窗':demo,'实际在线成功窗':online,'有效交互步':s['eligible_steps'],
                    '交互回合':s['completed_episodes']-10,'筛选器跳过次数':s['filter_skipped_updates']}
        policies[arm]=trials(folder/'evaluation.json',goal,arm,False)
        policies[arm+'首候选']=trials(folder/'vla-evaluation.json',goal,arm,True)
        policies[arm+'等交互']=trials(folder/'equal-budget.json',goal,arm,False)
        if arm=='M' and complete(goal,'swap-M'):
            policies['换回P']=trials(folder/'swap-evaluation.json',goal,arm,False)
        if arm in ('E','M') and complete(goal,'cross-'+arm):
            other='5S' if goal=='5L' else '5L'
            other_f=out(other,'W')/'sft-evaluation.json'
            if complete(other,'W'):
                cross=trials(folder/'cross-evaluation.json',other,arm,True)
                stats[arm]['另一目标首候选相对其起点']=contrast(cross,trials(other_f,other,'W',True))
    if len(beginnings)>1:stats['预热后前五步回放文件逐字节一致']=len(set(beginnings.values()))==1
    stats['成功局数和曾入屉局数（各30局）']={k:[sum(int(r['success']) for r in v),
             sum(r['first_stage_steps']['in'] is not None for r in v)] for k,v in policies.items()}
    pairs=[('M','P'),('F','W'),('E','F'),('M','F'),('M','E'),('E首候选','P'),
           ('F首候选','P'),('M首候选','P'),('换回P','M'),('M等交互','E等交互'),('M等交互','F等交互')]
    stats['同初态配对']={a+' 相对 '+b:contrast(policies[a],policies[b]) for a,b in pairs
                    if a in policies and b in policies}
    if 'M' in stats and not stats['M']['实际在线成功窗']:stats['提醒']='M 未收到在线成功监督，不能判断在线 BC 的影响'
    return stats

if __name__=='__main__':
    print(json.dumps({g:audit(g) for g in GOALS},ensure_ascii=False,indent=2))
