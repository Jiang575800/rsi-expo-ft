"""在三卡任务结束前取回联合学习权重，只读分块并按实际训练指纹逐项核验。"""

import sys, time, os, json, hashlib, base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from link import dp, OUT, get, ag
from transfer import digest, invoke, retry, WORK


def fetch():
    for _ in range(200):
        info = dp.remote("""p=w/'weights.npz'
print('BUNDLE',p.stat().st_size if (w/'weights.json').exists() else 0)""")
        size = int(info.split("BUNDLE ")[1].strip().split()[0])
        if size:
            break
        time.sleep(10)
    assert size > 0
    meta = json.loads(get("weights.json").read_bytes())
    sha = meta["protocol"]["weights"]
    assert meta["protocol"]["job_id"] == dp.dl.cmd[4] and len(sha) == 64
    dest = OUT / "weights.npz"
    step = 4 * 1024**2

    def part(i):
        path = WORK / (sha[:12] + "-%04d" % i)
        if not path.exists():
            code = f"""import base64,hashlib
with open({dp.ROOT!r}+'/weights.npz','rb') as f:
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

    print("联合权重字节数", size, flush=True)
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
