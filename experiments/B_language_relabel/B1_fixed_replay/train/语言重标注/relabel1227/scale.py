"""监督覆盖验收后直接运行扩样。单进程串行推进，单组失败不妨碍其余完整对照。"""
from dispatch import *
import coverage, harvest, report

def pairs(pool,seed):
    sizes=('large','small') if (pool+seed)%2==0 else ('small','large')
    for j,size in enumerate(sizes):
        arms=('replay','relabel') if (j+pool+seed)%2==0 else ('relabel','replay')
        for arm in arms:
            yield f'p{pool}-{size}-{arm}-{seed}','scale',arm,seed,HOME/f'pool-{pool}'/size

def expert(seed):
    return f'scale-main-{seed}','scale','main',seed,HOME/'staged'

def baseline():
    return 'scale-base','scale','base',0,HOME/'staged'

def manifest():
    return dict(训练起点=vr.CHECKPOINT,训练初态配额=QUOTAS,每池每初态最多尝试=LIMIT,
        采集种子公式='9300000+池号×100000+初态×1000+尝试序号，序号从 1 开始',
        池=list(POOLS),池内抽样种子=[122700+p for p in POOLS],扩样训练种子=list(TRAIN),
        扩样评测种子=list(EVAL),评测初态=list(range(20,50)),监督覆盖组=[s[0] for s in coverage.plan()],
        扩样组=[baseline()[0]]+[expert(s)[0] for s in TRAIN]+[
            spec[0] for s in TRAIN for p in POOLS for spec in pairs(p,s)],
        重复复验阈值='重复组相对原组有至少 6/150 局成功判定变化时，补跑同版旧 A/B/C 三个训练种子中剩余八组',
        筛选='全程主令原生成功、关稳前未触碗或上柜、无重开、有至少 80 步后段、双指同触后抬升 5 厘米、五窗不重叠、轨迹及窗口去重',
        更新次数=[65,130],每批专家窗=6,每批辅助窗=2,权重=.25,学习率=pilot.LR,
        判据='大池 C−B 每池平均和每训练种子平均均正，合并布局区间下界大于零。扩样交互为大池标签差减小池标签差。')

def plan_check():
    path=HOME/'plan.json'
    require(read(path)==json.loads(json.dumps(manifest())),'运行计划发生变化')
    for name,h in read(HOME/'versions.json').items():
        require(digest(HOME/name)==h,'运行程序变化 '+name)
    originals()

def ready(name):
    folder=HOME/name
    if not folder.exists():return False
    receipt=read(folder/'checked.json')
    require(read(folder/'complete.json')['episodes']==150
        and digest(folder/'config.json')==receipt['配置摘要'] and len(list(folder.glob('[0-9]*-*.json')))==150,
        '已发布结果不完整 '+name)
    return True

def ensure(spec):
    if not ready(spec[0]):group(*spec)

def coverage_result():
    if not (HOME/'staged').exists():build()
    for spec in coverage.plan():ensure(spec)
    if (HOME/'verified-coverage.json').exists():return
    check=report.repeated()
    result=report.paired_report(False)
    result['同种子重复']=check
    if check['触发同版复验']:
        log('旧组波动触发同版复验',**check)
        for seed in pilot.TRAIN:
            for arm in pilot.ARMS:
                ensure((f'repeat-{arm}-{seed}','repeat',arm,seed,OLD/'cache'))
        result['重新训练旧组后']=report.paired_report(False,rerun=True)
    report.publish('verified-coverage.json',result)
    log('第一阶段完整对照已核验',结果=result['整局']['C1−B1'],重复=check)

def acquire(p):
    name=f'pool-{p}'
    folder=unit(name,['harvest.py',p],lambda x:harvest.verify_pool(x,p),timeout=12*3600)
    info=read(folder/'collection.json')
    log('采集结算',pool=p,attempts=info['尝试'],accepted=info['入选'])
    return info['入选']==52

def report_scale(pools):
    require(tuple(sorted(pools))==POOLS,'数据池不全，不出完整结论')
    for name in manifest()['扩样组']:require(ready(name),'缺组 '+name)
    chosen=[r for p in pools for r in read(HOME/f'pool-{p}/large/verified.json')['records']]
    require(len(set(r['seed'] for r in chosen))==len(set(r['trajectory'] for r in chosen))==156
        and len({x for r in chosen for x in r['states']})==780,'池之间存在重复')
    data=report.paired_report(True)
    data['采集']=[{k:v for k,v in read(HOME/f'pool-{p}/collection.json').items()
                 if k!='清单'} for p in POOLS]
    data['完整评测局数']=9900
    report.publish('verified-scale.json',data)
    log('扩样完整对照已核验',结果=data['整局']['C大−B大'])

def main():
    plan_check()
    errors=[]
    def try_once(label,func,*args):
        try:return func(*args)
        except Exception as exc:
            log('独立步骤待复核',name=label,error=str(exc)[-450:])
            errors.append(label)
            traceback.print_exc()
            return None
    try_once('覆盖验收',coverage_result)
    require((HOME/'staged/verified.json').exists() and all(ready(x[0]) for x in coverage.plan()),
        '监督覆盖未验收，禁止扩样')
    log('扩样开始',groups=66,episodes=9900)
    full=[]
    def execute(spec):
        try_once(spec[0],ensure,spec)
    for p in POOLS:
        if try_once(f'采集池{p}',acquire,p):
            full.append(p)
            for spec in pairs(p,TRAIN[0]):execute(spec)
    execute(baseline())
    for s in TRAIN:
        execute(expert(s))
        if s!=TRAIN[0]:
            for p in full:
                for spec in pairs(p,s):execute(spec)
        if len(full)==3 and s in (TRAIN[0],TRAIN[2]):
            def partial():
                name=f'partial-through-{s}.json'
                if not (HOME/name).exists():
                    data=report.paired_report(True,seeds=TRAIN[:TRAIN.index(s)+1])
                    data['状态']='阶段性配对，仅供检查，未满足终测要求'
                    report.publish(name,data)
            try_once('阶段性核验'+str(s),partial)
    try_once('扩样终验',report_scale,full)
    log('本次调度结束，原调度器继续持锁',未通过=errors,完整数据池=full)
    require(not errors and len(full)==3 and (HOME/'verified-coverage.json').exists(),'需复核未通过项')

if __name__=='__main__':main()
