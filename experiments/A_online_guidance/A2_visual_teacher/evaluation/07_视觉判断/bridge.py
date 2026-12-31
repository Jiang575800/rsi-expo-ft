"""从指定作业只读取回无损观测，按局顺序询问，回传去标识的首切回执。"""
from pathlib import Path
import os,sys,pty,select,subprocess,base64,json,time,zipfile,fcntl,concurrent.futures as futures
from teacher import WORK,HERE,MODEL,Judge,digest,auth,require,_atomic,_read,PROMPT
import deploy_local as dl
import score
ROOT=dl.root+'/g30v1'
def state():
    raw=dl.run(f"""import os,json
from pathlib import Path
os.chdir({ROOT!r})
def read(p):return json.loads(Path(p).read_bytes())
s=read('status.json')
print('DATA '+json.dumps(dict(s=s,alive=Path('/proc/'+str(s['pid'])).exists(),train=read('train.json') if Path('train.json').exists() else None,obs=[read(p) for p in sorted(Path('obs').glob('*.json'))],sent=Path('verdicts.json').is_file(),n=len(list(Path('result').glob('*.json'))))))""")
    return json.loads(next(s[5:] for s in raw.splitlines() if s.startswith('DATA ')))

def download(file):
    code=f"""import os,base64,hashlib
from pathlib import Path
os.chdir({ROOT!r})
data=Path({file!r}).read_bytes()
print('G30',hashlib.sha256(data).hexdigest(),base64.b64encode(data).decode(),'END')"""
    m,s=pty.openpty()
    child=subprocess.Popen([*dl.cmd[:4],'-i',*dl.cmd[4:],code],stdin=s,stdout=s,stderr=s)
    os.close(s)
    parts=[]
    try:
        while select.select([m],[],[],80)[0]:
            try:chunk=os.read(m,262144)
            except OSError:break
            if not chunk:break
            parts.append(chunk)
        else:raise TimeoutError('云端画面读取超时')
        body=b''.join(parts)
        require(child.wait(5)==0 and b'G30 ' in body,'未取得云端文件')
        header,data=body.split(b'G30 ',1)[1].split(b' ',1)
        raw=base64.b64decode(data.split(b' END',1)[0].strip(),validate=True)
        require(digest(raw)==header.decode(),'传输校验失败')
        return raw
    finally:
        os.close(m)
        if child.poll() is None:child.kill();child.wait()

def fetch(meta):
    i=meta['init']
    require(i==11 or i in range(20,50),'超出先导范围')
    file='train.zip' if i==11 else f'obs/{i}.zip'
    dst=WORK/file
    if not dst.exists():
        for attempt in range(4):
            try:
                data=download(file)
                require(digest(data)==meta['sha'],'观测包错误')
                _atomic(dst,data)
                break
            except Exception as e:
                if attempt==3:raise
                print('重试下载',i,type(e).__name__,flush=True)
                time.sleep(3)
    require(digest(dst.read_bytes())==meta['sha'],'观测包摘要不符')
    return dst

def inspect_one(judge,meta,path,expected):
    i=meta['init']
    require(meta['n']==expected and expected%5==0,'已保存步数不符')
    with zipfile.ZipFile(path) as frames:
        require(frames.namelist()==[f'{j}.png' for j in range(1,expected+1)],'顺序错误')
        receipts=[]
        cut=None
        for t in range(5,expected+1,5):
            rec=judge.ask(i,t,[frames.read(f'{j}.png') for j in range(t-4,t+1)])
            receipts.append(rec)
            if rec['choice']=='CLOSED':
                cut=t
                break
    labels=[r['choice'] for r in receipts]
    row=dict(init=i,seed=442 if i==11 else 4200042,model=MODEL,effort='low',
             observations=meta['sha'],cut=cut,calls=len(labels),labels=labels,errors=labels.count(None),
             receipt_sha=digest(json.dumps(receipts,sort_keys=True).encode()),
             input_tokens=sum((r.get('usage') or {}).get('input_tokens',0) for r in receipts),
             output_tokens=sum((r.get('usage') or {}).get('output_tokens',0) for r in receipts))
    if i==11:
        require(rec['choice'],'训练联调失败，停止正式发送')
        print('训练联调',rec['actual_model'],rec['choice'],round(rec['seconds'],2),flush=True)
    else:
        _atomic(WORK/'verdict'/f'{i}.json',row)
        print('已判',i,cut,len(labels),row['errors'],flush=True)
    return row

def prepare():
    controls=score.load_controls()
    require(controls==score.load_controls(HERE/'baseline.csv'),'本地旧对照变化')
    remote=json.loads(download('controls.json'))
    require([x['init'] for x in remote]==list(range(20,50)),'基线不齐')
    for x in remote:
        a,c=x['arms'],controls[x['init']]
        for k in 'ASM':
            require((a[k]['step'],int(a[k]['success']),a[k]['cut'])==
                    (c[k.lower()+'_end'],c[k],c.get(k.lower()+'_cut')),'云端历史配对与本地不一致')
    _atomic(WORK/'controls.json',remote)
    _atomic(WORK/'protocol.json',dict(prompt=PROMPT,seed=4200042,model=MODEL,effort='low',
            sha=digest((HERE/'teacher.py').read_bytes()),length=50,train=11))
    return controls

def finish():
    raw=download('summary.json')
    dst=HERE/'回执'
    _atomic(dst/'summary.json',raw)
    subprocess.run([sys.executable,'-B',str(HERE/'score.py'),str(dst/'summary.json'),'--controls',
                    str(HERE/'baseline.csv'),'--out',str(dst)],check=True)
    for name in ['逐局.csv','统计.json','结果.md']:
        require((dst/name).read_bytes()==download('report/'+name),'云端统计与本地不一致')
    print('已完成并核对首批 30 局',flush=True)
    _atomic(WORK/'done.json',dict(sha=digest(raw)))

def poll():
    errors=0
    while True:
        try:
            result=state()
            _atomic(WORK/'status.json',result,update=True)
            return result
        except Exception as exc:
            errors+=1
            if errors>=30:raise
            print('连接重试',type(exc).__name__,flush=True)
            time.sleep(40)

def main():
    os.umask(0o077)
    WORK.mkdir(parents=True,exist_ok=True)
    lock=(WORK/'bridge.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (WORK/'done.json').exists():return
    ctl=prepare()
    print('已核对 30 条旧对照',time.ctime(),flush=True)
    judge=Judge()
    jobs={}
    smoke=False
    sent=False
    last=None
    with futures.ThreadPoolExecutor(max_workers=5) as pool:
        while True:
            data=poll()
            s=data['s'];phase=s['phase']
            status=(phase,len(data['obs']),data['n'])
            if last!=status:
                print(time.ctime(),*status,flush=True)
                last=status
            if phase=='complete':
                finish()
                return
            require(data['alive'] and phase!='error','云端进程停止，请查看 g30.log')
            if not data['sent'] and data['train']:
                if not smoke:
                    path=fetch(data['train'])
                    import curl_sol, types
                    auth()
                    env={k:os.environ[k] for k in curl_sol._ROUTE if k in os.environ}
                    env["RSI_TEACHER_API_KEY"]=os.environ.pop("RSI_TEACHER_API_KEY")
                    curl_sol.os=types.SimpleNamespace(environ=env)
                    inspect_one(judge,data['train'],path,5)
                    smoke=True
                for meta in data['obs']:
                    i=meta['init']
                    if i in jobs:continue
                    if judge.stop.is_set():raise RuntimeError('暂停教师')
                    path=fetch(meta)
                    jobs[i]=pool.submit(inspect_one,judge,meta,path,(ctl[i]['a_end']-1)//5*5)
                for future in jobs.values():
                    if future.done():future.result()
                if len(jobs)==30 and all(j.done() for j in jobs.values()) and not sent:
                    done=[jobs[i].result() for i in range(20,50)]
                    require(sum(j['calls'] for j in done)<=1320,'超出预算')
                    _atomic(WORK/'verdicts.json',done)
                    dl.folder='g30v1'
                    dl.upload(WORK/'verdicts.json')
                    sent=True
                    print('已回传首批30局决策',sum(j['calls'] for j in done),flush=True)
            time.sleep(45 if phase=='waiting_render' else 12)

if __name__=='__main__':main()
