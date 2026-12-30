"""仅接手指定 Q 组已经封存并退出的卡。每组保存独立的配对回执。"""
import time,os,sys,fcntl,subprocess as sp,traceback
import deploy as d
os.umask(0o077)
O=d.OUT
O.mkdir(exist_ok=True)
assert d.digest(d.BUNDLE/'manifest.json')=='fc2be311745eaef0ac9ae6c38d8dfa3af3a48e4c0e4cb2529116927987ed128a'
def emit(*words):print(time.strftime('%F %T'),*words,flush=True)
def run():
    procs={};tries={}
    while time.time()<d.END+200 and not (O/'HOLD').exists():
        try:
            now=time.time()
            if now<d.END-2890:
                time.sleep(min(60,d.END-2890-now));continue
            s=d.request('status')
            assert abs(now-s['now'])<100 and s['deadline']==d.END
            d.wire.save(O/'latest.json',s,mutable=True)
            for g in (0,2,1):
                n=d.name(g);v=s['runs'][n]
                assert v['previous']==d.PREV[g]
                if not v['started']:
                    if v['sealed'] and int(s['devices'][g][2])<1024 and time.time()<d.END-275 and not (O/f'HOLD-{g}').exists():
                        try:
                            z=d.request('start',g)
                            assert z['spec']['gpu']==g and z['spec']['previous']['name']==d.PREV[g]
                            emit('交叉复测',g,n,v['expected'])
                        except Exception as e:emit('交接检查',g,str(e)[:180])
                elif v.get('done') and not (O/n/'checked.json').exists():
                    if g in procs and procs[g].poll() is None:continue
                    if tries.get(g,0)>=4:continue
                    procs[g]=sp.Popen([sys.executable,'-B','-u',str(d.LOCAL/'deploy.py'),'collect',str(g)],stdout=(O/(n+'.log')).open('a'),stderr=sp.STDOUT)
                    emit('独立回收',n)
                    tries[g]=tries.get(g,0)+1
                elif v.get('failed'):emit('需复查',g)
            if all((O/d.name(g)/'checked.json').exists() for g in (0,2,1)):
                emit('汇总',d.compare()['paired_only']);return
            time.sleep(17)
        except Exception as e:
            emit('检查异常',str(e)[:170]);time.sleep(20)
if __name__=='__main__':
    if sys.argv[1:]==['go']:
        with (O/'runner.lock').open('a') as guard,(O/'transfer.log').open('a') as log:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.stdout=sys.stderr=log
            emit('等待指定 Q 组在三张卡逐一结束')
            run()
    elif (O/'latest.json').exists():
        s=d.read(O/'latest.json')
        print('交叉评估快照秒',round(time.time()-s['now']))
        for n,x in s['runs'].items():
            print(n,*(f'{k}={x[k]}' for k in ('sealed','started','live','tests','expected','done','failed') if k in x),'已验收' if (O/n/'checked.json').is_file() else '')
        print('\n'.join((O/'transfer.log').read_text().splitlines()[-3:]))
