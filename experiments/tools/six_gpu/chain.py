"""本夜任务 1 三卡衔接。复核测试协议、训练回执、独占锁和显存，逐卡交接，不终止任何训练。"""
from pathlib import Path
import sys,os,json,time,subprocess as sp,fcntl,traceback
import importlib.util
root=Path(__file__).resolve().parent
os.umask(0o077)
sys.path.insert(0,str(root/'qstudy'))
import deploy as q
sys.path.insert(0,str(root/'same621'))
import same621.deploy as base
from settings import read,save,END
import control
OUT=root/'pipeline'; OUT.mkdir(exist_ok=True)
PLAN={0:['q621a','q621d','before621','q622d'],1:['dyn622off','q622a','q622u'],2:['q621b','q621u','q622b']}
assert END==1798588800 and q.sha((q.BASEDIR/'manifest.json').read_bytes())=='e116eb1e8f1eb2c0f403dd780b50d753c428b85e59fb784ff7b6ba7fc6045e92'
assert q.sha((base.BUNDLE/'manifest.json').read_bytes())=='aad0626a18fd10b343b5ef8b0c2f1a5bcb01bda47db3e0e74caa5dae7d9d7f5b'
def emit(msg,*xs):
    print(time.strftime('%F %T'),msg,*xs,flush=True)
def receipt(name):
    return (base.OUT if name=='before621' else root/'qstudy/runs'/name)/'checked.json'
def collect(name):
    return sp.Popen([sys.executable,'-B','-u',str(root/('same621' if name=='before621' else 'qstudy')/'deploy.py'),'collect']+([] if name=='before621' else [name]),
                   stdout=(OUT/f'{name}.collect.log').open('a'),stderr=sp.STDOUT,stdin=sp.DEVNULL)
def audit(arms):
    for seed in (621,622):
        items=[v['inputs'] for n,v in arms.items() if n.startswith(f'q{seed}') and 'inputs' in v]
        for key in ('source_archive','source_weights','plan_hash','bank_hash','recipe_hash','optimizer_initial','gate_exposures'):
            assert len({x[key] for x in items})<=1,(seed,key,'对照输入有差异')
        if items:
            h=read(root/f'demo/runs/dyn{seed}on/done.json')
            assert items[0]['source_archive']==h['archive'] and items[0]['source_weights']==h['weights']
def follow():
    procs={}
    tries={}
    while time.time()<END+240 and not (OUT/'HOLD').exists():
        try:
            ui=read(root/'demo/latest.json')
            s=q.stat()
            if ui['stop'] or s['stop']:return
            rows=s['arms'].copy()
            if rows.get('q621d',{}).get('trained') or (OUT/'before621.started').exists():
                pre=base.request('status')
                if pre['started']:rows['before621']=pre
            save(OUT/'status.json',dict(now=s['now'],devices=s['devices'],runs=rows),mutable=True)
            for n,v in rows.items():
                if not v.get('done') or receipt(n).exists():continue
                if n in procs and procs[n].poll() is None:continue
                if tries.get(n,0)>=4:continue
                emit('发起校验下载',n)
                procs[n]=collect(n);tries[n]=tries.get(n,0)+1
            if all(receipt(n).exists() for lane in PLAN.values() for n in lane if n!='dyn622off'):return
            if time.time()>END-3780:
                if all(v.get('done') and receipt(n).exists() for n,v in rows.items()):return
                time.sleep(40);continue
            audit(rows)
            if abs(ui['now']-time.time())>125:raise RuntimeError('在线快照未刷新')
            rows['dyn622off']=ui['arms']['dyn622off']
            for idx,lane in PLAN.items():
                if (OUT/f'HOLD-{idx}').exists():continue
                for n in lane:
                    if n in rows:
                        v=rows[n]
                        assert v['spec']['gpu']==idx
                        if not v['done']:break
                        if n=='dyn622off' and not v['next']:
                            if not (root/'demo/runs/dyn622off/verified.zip').exists():break
                            emit('该卡主终测已封存，局末交卡',idx)
                            control.release([n]);break
                        if v['live']:break
                        continue
                    assert n not in ('dyn622off','q621a','q621b')
                    if int(s['devices'][idx][2])>=1024:break
                    if n!='before621':
                        seed,arm=q.args(n)
                        if not (root/f'demo/runs/dyn{seed}on/checked.json').exists():break
                        if arm=='U' and not rows[f'q{seed}a']['inputs']['gate_exposures']:break
                        res=q.stat('start',seed,arm,idx)
                    else:
                        res=base.request('start',idx)
                    assert res['spec']['gpu']==idx
                    save(OUT/f'{n}.started',res['spec'])
                    emit('封存后开始下游',idx,n,res.get('pid'))
                    break
            time.sleep(28)
        except Exception as e:
            emit('交接待复核',type(e).__name__,str(e)[:220])
            traceback.print_exc(limit=2)
            time.sleep(35)
if __name__=='__main__':
    if sys.argv[1:]==['go']:
        with (OUT/'coordinator.lock').open('a') as lock,(OUT/'log').open('a') as log:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.stdout=sys.stderr=log
            emit('开始三卡衔接',PLAN)
            follow()
            emit('结束衔接')
    else:
        if (OUT/'status.json').exists():
            s=read(OUT/'status.json')
            print('下游快照秒',round(time.time()-s['now']))
            for n,v in s['runs'].items():
                print(n,'GPU',v['spec']['gpu'],'采样',v.get('inputs',{}).get('gate_exposures','-'),'训练',v.get('updates','-'),'评估',v.get('test',v.get('before',0)),v.get('score',''),'运行' if v['live'] else '已退出','已验收' if receipt(n).exists() else '','异常' if v.get('error') or v.get('failed') else '')
        if (OUT/'log').exists():print('\n'.join((OUT/'log').read_text().splitlines()[-4:]))
