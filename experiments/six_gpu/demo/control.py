"""本地调度信号。只暂停新增配对或请求已归档组在补测局末交卡。"""
from settings import *
from night import requests
def hold():
    (BASE/'HOLD_NEW_PAIRS').touch(mode=0o600,exist_ok=True)
def release(names):
    assert names
    for n in names:args(n)
    hold()
    for n in names:(BASE/f'RELEASE_EXTRA-{n}').touch(mode=0o600,exist_ok=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['hold']:hold()
    elif a and a[0]=='release':release(a[1:])
    elif a!=['status']:raise SystemExit('用法 control.py hold | release dyn621on [...] | status')
    h,r=requests()
    print('暂停开启新的 623 及后续配对',h,'要求结束补测的分组',sorted(r))
    if (BASE/'latest.json').exists():
        status=read(BASE/'latest.json')
        print('快照年龄（秒）',round(time.time()-status['now'],1))
        for name,v in status['arms'].items():
            g=v['spec']['gpu']
            others=[n for n,w in status['arms'].items() if n!=name and w['spec']['gpu']==g and w['live']]
            print(name,'GPU',g,'PID',v['pid'],'更新',v['updates'],'终测',v['after'],'补测',v['extra'],'原进程退出',not v['live'],'同卡复测进程',others,'显存 MiB',status['devices'][g][2])
