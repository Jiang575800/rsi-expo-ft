"""云端的收发端，只提交本轮教师回执，只读当前待决的双视角请求。"""
import os,sys,time,json,base64,hashlib,select,tty
from pathlib import Path
D=Path(__file__).resolve().parent
assert D.parent==Path('/trisol/output/rsi-guide-single-1221/night1229demov2') and D.name.startswith("dyn")
os.umask(0o077)
def emit(*args):
    print("RSI10",*args,flush=True)
def recv():
    if not select.select([sys.stdin],[],[],420)[0]:
        raise TimeoutError("等待本地响应超时")
    line=sys.stdin.buffer.readline(65536)
    if not line: raise EOFError()
    return line.strip().split()
def run():
    if sys.stdin.isatty(): tty.setraw(sys.stdin.fileno())
    if sys.argv[1:]==["probe"]:
        emit("READY")
        assert recv()==[b"CHECK",b"10"]
        emit("OK",hashlib.sha256((D/"plan.json").read_bytes()).hexdigest())
        return
    start=beat=time.monotonic()
    while time.monotonic()-start<3600*6:
        if (D/"STOP").exists() or (D.parent/"STOP").exists() or time.time()>=1798588800:
            emit("STOP")
            return
        if (D/"trained.json").exists():
            emit("TRAINED")
            return
        if (D/"run1.log").exists() and "Traceback (most recent call last)" in (D/"run1.log").read_text(errors="replace")[-4096:]:
            emit("FAILED")
            return
        requests=sorted(f for pattern in ("g??-*.zip","r??.zip") for f in D.glob(pattern) if not (D/("answer-"+f.stem+".json")).exists())
        if not requests:
            if time.monotonic()-beat>15:
                emit("WAIT",len(list(D.glob("update-*.json"))),len(list(D.glob("train-*.json"))))
                beat=time.monotonic()
            time.sleep(.25)
            continue
        p=requests[0]
        data=p.read_bytes()
        h=hashlib.sha256(data).hexdigest()
        emit("ASK",p.name,h,base64.b64encode(data).decode())
        cmd,key,reply=recv()
        assert cmd==b"REPLY" and key.decode()==h
        raw=base64.b64decode(reply,validate=True)
        a=json.loads(raw)
        assert a["input"]==h
        if p.name.startswith("g"):
            assert p.stem==f"g{a['ep']:02}-{a['t']}" and a["choice"] in ("MAIN","CLOSE","PUT") and len(a["threads"])==1
        else:
            assert p.stem==f"r{a['review']['id']:02}" and len(a["review"]["threads"])==2
        dest=D/("answer-"+p.stem+".json")
        if not dest.exists():
            tmp=dest.with_suffix(".part"+str(os.getpid()))
            tmp.write_bytes(raw)
            try:os.link(tmp,dest)
            except FileExistsError:pass
            finally:tmp.unlink()
        assert dest.read_bytes()==raw
        emit("SAVED",p.stem,hashlib.sha256(raw).hexdigest())
if __name__=="__main__":run()
