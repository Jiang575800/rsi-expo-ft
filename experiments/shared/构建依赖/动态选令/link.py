"""本轮独立的请求、响应和回执。复用上一版只读模型调用与传输接口。"""

import sys, json, os, time, zipfile, io, binascii
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "任务1三阶段Agent-20261228"
sys.path.insert(0, str(OLD))
import agents as ag, deploy as dp, live, label
from concurrent.futures import ThreadPoolExecutor

os.umask(0o077)
NAME = "dyn10task11229"
OUT = HERE / "回执"
OUT.mkdir(exist_ok=True)
dp.NAME = NAME
dp.ROOT = dp.dl.root + "/" + NAME
ag.LOG = live.LOG = label.LOG = dp.OUT = OUT
ag.LIMIT = 1450


def upload(path):
    dp.dl.folder = NAME
    dp.dl.upload(path)


def get(name):
    p = OUT / name
    if not p.exists():
        for attempt in range(5):
            try:
                raw = dp.download(name)
                break
            except (binascii.Error, RuntimeError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                assert z.testzip() is None
        else:
            json.loads(raw)
        with p.open("xb") as f:
            f.write(raw)
    return p


def start(name):
    print(
        dp.remote(
            "import subprocess\nos.chdir(w)\nsubprocess.run(['python3','-B','lease.py',"
            + repr(name)
            + "],check=True)"
        )
    )


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "plan":
        ag.auth()
        print(ag.plan())
        upload(OUT / "plan.json")
    elif job == "push":
        with ThreadPoolExecutor(4) as t:
            list(t.map(upload, [HERE / f for f in sys.argv[2:]]))
    elif job == "get":
        for f in sys.argv[2:]:
            print(get(f))
    elif job == "start":
        start(sys.argv[2])
    elif job == "status":
        print(
            dp.remote("""os.chdir(w)
for p in sorted(w.glob('*.log')): print(p.name,p.read_text(errors='replace')[-1400:])
print(sorted(p.name for p in w.glob('*.json'))[-12:])""")
        )
