"""原单卡顺序接续。仅唤醒任务 1 的指定暂停进程，绝不处置前序作业。"""

import fcntl, hashlib, json, os, subprocess as sp, sys, time, traceback
from pathlib import Path
from link import dp, ag, OUT, HERE, get
import serve, verify_rl, replay_rl

JOB = "__RSI_JOB_PRIMARY__"
PINS = {
    "run1-init.json": "c9ddd3f50cdfe5137ded714b5de73492e8ab85ebd75caf4d0589791dcf1cf506",
    "plan.json": "5ace5ac9bb000ab72cbd82b9fc951e5737efc8f98978a5db153105c51da667f7",
    "update-001.json": "2bba3843c3cbb08bf4e46c0ed2a2eeadc5a2bc481d682815cf95b2a589e81ff2",
}
PREV = ("hr1229on", "hr1229off")


def check_local():
    assert dp.dl.cmd[4] == JOB and dp.dl.cmd[6] == "__RSI_TEAM_PRIMARY__"
    assert dp.ROOT == "/trisol/output/rsi-guide-single-1221/rl1229task1"
    for k, h in PINS.items():
        assert ag.sha((OUT / k).read_bytes()) == h
    assert (
        "--fsdp_devices=1" in json.loads((OUT / "run1-init.json").read_bytes())["args"]
    )
    assert not (OUT / "STOP").exists()


REMOTE = """
import fcntl,signal,subprocess as sp
root=w.parent
def load(p):return json.loads(p.read_bytes())
def check(x,reason):
 if not x:raise RuntimeError('BLOCKED '+reason)
def run():
 for name,key in pins.items():check(hashlib.sha256((w/name).read_bytes()).hexdigest()==key,'receipt mismatch')
 if (w/'done.json').exists():return dict(status='finished')
 check(not (w/'STOP').exists() and not (root/'relabel1226/RELEASE').exists(),'stop requested')
 pid=int((w/'run1.pid').read_text())
 check(pid==1549107,'pid')
 proc=Path('/proc')/str(pid)
 check(proc.exists(),'process missing')
 def state():
  fields=(proc/'stat').read_text().split()
  check(fields[21]=='510864307' and fields[1]=='(run1.py)','start identity')
  check((proc/'fd/1').resolve()==w/'run1.log' and (proc/'fd/3').resolve()==root/'gpu2-task1-continuation.lock','process identity')
  return fields[2]
 if state()!='T':return dict(status='active',pid=pid)
 pre={}
 for a in previous:
  d=root/a
  mark=d/'done.json'
  valid=mark.exists() and load(mark)['state']['updates']==64 and (d/'verified.zip').is_file()
  pre[a]=dict(train=len(list(d.glob('train-*.json'))),updates=len(list(d.glob('update-*.json'))),eval=len(list(d.glob('after-*.json'))),done=bool(valid))
 out=dict(status='queued',pending=pre,pid=pid,card=2)
 if not all(v['done'] for v in pre.values()):return out
 with (root/'gpu2-hindsight1229.lock').open('r') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:return dict(out,wait='prior lock')
  def smi(k):return sp.check_output(['nvidia-smi','-i','2',k,'--format=csv,noheader,nounits'],text=True).strip()
  check(smi('--query-gpu=uuid')=='__RSI_GPU_2__','gpu mismatch')
  apps=smi('--query-compute-apps=pid').split()
  if apps!=[str(pid)]:return dict(out,wait='other GPU processes')
  check(state()=='T','not stopped')
  if not go:return dict(out,status='ready')
  os.kill(pid,signal.SIGCONT)
  return dict(out,status='resumed',at=time.time())
print('SINGLE_RSI '+json.dumps(run()))
"""


def inspect_queue(go=False):
    check_local()
    script = (
        "pins="
        + repr(PINS)
        + "\nprevious="
        + repr(PREV)
        + "\ngo="
        + repr(go)
        + "\n"
        + REMOTE
    )
    out = dp.remote(script)
    return json.loads(
        next(x[11:] for x in out.splitlines() if x.startswith("SINGLE_RSI "))
    )


def emit(event):
    item = dict(at=time.strftime("%Y-%m-%d %H:%M:%S %z"), job=JOB, **event)
    with (OUT / "单卡接续.jsonl").open("a") as fp:
        fp.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(item, flush=True)


def run():
    previous = None
    while True:
        check_local()
        try:
            state = inspect_queue(True)
        except (sp.TimeoutExpired, RuntimeError, StopIteration) as e:
            if "BLOCKED" in str(e):
                raise
            state = dict(status="retry", reason=type(e).__name__)
        if state != previous:
            emit(state)
            previous = state
        if state["status"] in ("finished", "resumed", "active"):
            break
        time.sleep(45)
    if state["status"] != "finished":
        serve.run()
    for n in ("done.json", "verified.zip"):
        get(n)
    summary, report, _ = verify_rl.verify()
    emit(
        dict(
            status="verified",
            results=summary["scores"],
            updates=summary["optimizers"],
            failed_windows=summary["failure_windows"],
        )
    )
    replay_rl.make()
    sp.run(["node", "check_replay.js"], cwd=HERE, check=True)
    import collect_single

    collect_single.fetch()
    assert (
        summary["weights"]
        == json.loads((OUT / "联合权重复核.json").read_bytes())["sha256"]
    )
    assert json.loads((OUT / "weights.json").read_bytes())["marks"] == report["marks"]
    emit(
        dict(status="complete", archive=summary["archive"], weights=summary["weights"])
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--queue"]:
        with (OUT / "resume.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run()
            except Exception as e:
                emit(dict(status="exception", error=type(e).__name__))
                raise
    else:
        print(inspect_queue(False))
