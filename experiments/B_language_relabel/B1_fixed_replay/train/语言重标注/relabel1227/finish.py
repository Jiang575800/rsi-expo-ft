"""队尾独立检查。只允许接续一次未完成部分，完成后保留原工作区锁。"""
from scale import *

if __name__=='__main__':
    plan_check()
    if not all((HOME/f'verified-{stage}.json').exists() for stage in ('coverage','scale')):
        log('进入队尾接续，跳过已验收的组')
        main()
    for stage in ('coverage','scale'):
        data=read(HOME/f'verified-{stage}.json')
        require(data['整局']['交互效应']['布局区间'] and data['训练种子']==list(
            pilot.TRAIN if stage=='coverage' else TRAIN),'成组验收失败')
    names=manifest()['监督覆盖组']+manifest()['扩样组']
    require(len(names)==len(set(names))==73 and all(ready(n) for n in names),'任务未全部完成')
    files=['plan.json','versions.json','verified-coverage.json','verified-scale.json']
    report.publish('complete.json',dict(预定评测局数=10950,有条件增加评测局数=1200 if
        read(HOME/'verified-coverage.json')['同种子重复']['触发同版复验'] else 0,
        回执摘要={p:digest(HOME/p) for p in files}))
    log('全部阶段通过，继续保留原调度器与物理2号卡锁')
