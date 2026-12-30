"""在原作业物理卡 2 上排在已存在的开关实验之后。不会暂停、释放或更改其他作业。"""
from pathlib import Path
import json,sys,os,fcntl,time,subprocess as sp,traceback
from link import dp,OUT,HERE,ag,start,get
from stage import JOB,BASE,checked
import relay

REMOTE="""
def progress(d):
 return dict(start=(d/"run1.pid").is_file(),before=len(list(d.glob("before-*.json"))),episodes=len(list(d.glob("train-*.json"))),updates=len(list(d.glob("update-*.json"))),test=len(list(d.glob("after-*.json"))),done=(d/"done.json").exists() and (d/"verified.zip").exists())
def status():
 if not all(hashlib.sha256((w/k).read_bytes()).hexdigest()==v for k,v in expected.items()):return dict(state="mismatch")
 if (w/"STOP").exists() or (w.parent/"relabel1226/RELEASE").exists():return dict(state="stop")
 cur=progress(w)
 if cur["done"]:return dict(state="finished",run=cur)
 if cur['start']:
  pid=int((w/"run1.pid").read_text())
  if not Path("/proc",str(pid)).exists() or "Traceback (most recent call last)" in (w/"run1.log").read_text(errors="replace")[-4000:]:
   return dict(state="error",run=cur,pid=pid)
  if (w/"run1-init.json").exists():
   a=json.loads((w/"run1-init.json").read_bytes())
   if a["checkpoint"]!=base or a["expert_end"]!=6475 or a["decision_interval"]!=10 or a["update_budget"]!=64 or a["plan"]!=expected["plan.json"]:
    return dict(state="mismatch")
  return dict(state=("testing" if (w/"trained.json").exists() else "learning" if (w/"before.json").exists() else "initial"),pid=pid,run=cur)
 prev={k:progress(w.parent/k) for k in ("hr1229on","hr1229off")}
 if all(p["done"] and p["updates"]==64 for p in prev.values()):return dict(state="ready",prev=prev)
 return dict(state="queued",prev=prev)
print("ST10 "+json.dumps(status()))
"""
def progress():
    payload="expected="+repr(checked())+"\nbase="+repr(BASE)+"\n"+REMOTE
    raw=dp.remote(payload)
    return json.loads(next(x[5:] for x in raw.splitlines() if x.startswith("ST10 ")))
def emit(**ev):
    event=dict(at=time.strftime("%F %T %z"),job=JOB,**ev)
    with (OUT/"排队与执行.jsonl").open("a") as fp:
        print(json.dumps(event,ensure_ascii=False),file=fp)
    print(event,flush=True)
def run():
    last=None
    failures=0
    while True:
        if (OUT/"STOP").exists():
            emit(state="local_stop")
            return
        try:
            s=progress()
        except (RuntimeError,sp.TimeoutExpired,StopIteration,OSError) as exc:
            emit(state="retry",error=type(exc).__name__)
            time.sleep(30)
            continue
        if s!=last:
            emit(**s)
            last=s
        state=s["state"]
        if state in ("stop","error","mismatch"):
            raise RuntimeError(s)
        if state=="queued":
            time.sleep(80)
        elif state=="ready":
            try:start("run1")
            except (RuntimeError,sp.TimeoutExpired) as exc:
                emit(state="lease_retry",error=type(exc).__name__)
                time.sleep(20)
            time.sleep(5)
        elif state in ("initial","testing"):
            if s["run"]["before"] and not (OUT/"run1-init.json").exists():
                try:get("run1-init.json")
                except Exception:pass
            time.sleep(8 if s["run"]["before"]>=118 and state=="initial" else 50)
        elif state=="learning":
            try:
                if failures>=2:
                    relay.fallback()
                    failures=0
                else:
                    status=relay.session()
                    if status=="TRAINED":emit(state="trained")
                    elif status in ("STOP","FAILED"):raise InterruptedError(status)
                    failures=0
            except InterruptedError:raise
            except Exception as ex:
                failures+=1
                emit(state="relay_retry",error=type(ex).__name__,n=failures)
                time.sleep(min(90,failures*4))
        elif state=="finished":
            from finalize import finish
            for k in range(6):
                try:
                    result=finish()
                    emit(state="complete",**result)
                    return
                except (RuntimeError,sp.TimeoutExpired,OSError,TimeoutError) as exc:
                    emit(state="download_retry",error=type(exc).__name__)
                    if k==5:raise
                    time.sleep(30)
        else:raise ValueError(state)
if __name__=="__main__":
    if sys.argv[1:]==["--run"]:
        with (OUT/"service.lock").open("a") as f, (OUT/"服务.log").open("a",buffering=1) as log:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (OUT/"service.pid").write_text(str(os.getpid()))
            sys.stdout=sys.stderr=log
            try:run()
            except BaseException as exc:
                emit(state="exception",error=type(exc).__name__)
                traceback.print_exc()
                sys.exit(1)
    else:print(progress())
