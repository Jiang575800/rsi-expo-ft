"""从原单卡工作区取回联合学习权重，只读分块并按实际训练指纹逐项核验。"""

import sys, time, os, json, hashlib, base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from link import dp, OUT, get, ag
import pty, select
import subprocess as sp
from stage import JOB,checked
PINS=checked()

WORK = Path("/private/tmp/rsi-dyn10task11229-w1")
WORK.mkdir(exist_ok=True, mode=0o700)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def invoke(cmd, code):
    m, s = pty.openpty()
    child = sp.Popen([*cmd[:4], "-i", *cmd[4:], code], stdin=s, stdout=s, stderr=s)
    os.close(s)
    a = bytearray()
    try:
        while select.select([m], [], [], 75)[0]:
            try:
                chunk = os.read(m, 262144)
            except OSError:
                break
            if not chunk:
                break
            a.extend(chunk)
        else:
            raise TimeoutError()
        if child.wait(5) != 0 or b"RSIDONE" not in a:
            raise RuntimeError(bytes(a[-260:]) if len(a) < 3000 else len(a))
        return bytes(a)
    finally:
        os.close(m)
        if child.poll() is None:
            child.kill()
            child.wait()


def retry(fn):
    for k in range(6):
        try:
            return fn()
        except Exception as e:
            print("重试", type(e).__name__, str(e)[:200], flush=True)
            if k == 5:
                raise
            time.sleep(2 + k)


def receive(folder,name,dest,sha):
    assert folder in ("dyn10task11229","hr1229on","hr1229off")
    assert name in ("weights.npz","verified.zip")
    assert dp.dl.cmd[4]==JOB and dp.dl.cmd[6]=="__RSI_TEAM_PRIMARY__" and len(sha)==64
    src=dp.dl.root+"/"+folder+"/"+name
    info=retry(lambda:dp.remote(f"print('BUNDLE',Path({src!r}).stat().st_size)"))
    size=int(info.split("BUNDLE ")[1].strip().split()[0])
    assert size>0
    step = 4 * 1024**2

    def part(i):
        path = WORK / (sha[:12] + "-%04d" % i)
        if not path.exists():
            code = f"""import base64,hashlib
with open({src!r},'rb') as f:
 f.seek({i * step})
 b=f.read({step})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
            r = invoke(dp.dl.cmd, code)
            h, b = r.split(b"RSIDATA ", 1)[1].split(b" ", 1)
            data = base64.b64decode(b.split(b" RSIDONE")[0], validate=True)
            assert digest(data).encode() == h and len(data) == min(
                step, size - i * step
            )
            path.write_bytes(data)
            if i % 10 == 0:
                print("已核验分片", i, flush=True)
        return path

    print(folder,name,"字节数",size,flush=True)
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        with ThreadPoolExecutor(4) as pool, tmp.open("wb") as f:
            for p in pool.map(
                lambda i: retry(lambda: part(i)), range((size + step - 1) // step)
            ):
                f.write(p.read_bytes())
        with tmp.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
        tmp.rename(dest)
    with dest.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    return dest


def fetch():
    meta=json.loads(get("weights.json").read_bytes())
    assert meta["protocol"]["plan"]==PINS["plan.json"] and "--fsdp_devices=1" in meta["protocol"]["args"]
    receive("dyn10task11229","weights.npz",OUT/"weights.npz",meta["protocol"]["weights"])
    audit()


def audit():
    p = OUT / "weights.npz"
    meta = json.loads((OUT / "weights.json").read_bytes())
    with p.open("rb") as f:
        check = hashlib.file_digest(f, "sha256").hexdigest()
    assert meta["protocol"]["weights"] == check
    groups = meta["marks"][-1]["params"]
    names = {k + "/" + n: h for k, g in groups.items() for n, h in g.items()}
    with np.load(p, allow_pickle=False) as z:
        assert set(names) == set(z.files)
        for k, h in names.items():
            assert digest(z[k].tobytes()) == h, k
    proof = dict(
        sha256=check,
        bytes=p.stat().st_size,
        arrays=len(names),
        groups={k: len(g) for k, g in groups.items()},
    )
    ag.save(OUT / "联合权重复核.json", proof)
    print(proof)


if __name__ == "__main__":
    if "fetch" in sys.argv:
        fetch()
    else:
        audit()
