"""单卡 Demo 的云端收发。仅允许指定的任务程序、菜单和判断文件。"""

import sys, hashlib, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "在线引导单卡-20261221"))
import deploy_local as dl

NAME = "demo1228agents"
ROOT = dl.root + "/" + NAME
OUT = HERE / "回执"


def remote(code):
    return dl.run(
        "from pathlib import Path\nimport json,os,sys,time,hashlib,zlib,base64\nos.umask(0o077)\nw=Path("
        + repr(ROOT)
        + ")\n"
        + code
    )


def upload(p):
    assert p.name in ("worker.py", "launch.py", "plan.json", "learn.py", "contract.py") or re.fullmatch(
        r"answer-[a-zA-Z0-9-]+\.json", p.name
    )
    dl.folder = NAME
    dl.upload(p)


def download(name):
    assert name == "samples.npz" or re.fullmatch(r"[a-zA-Z0-9-]+\.(zip|json|jpg)", name)
    sys.path.insert(0, str(HERE.parent / "任务1逐次关屉-20261226"))
    import bridge

    bridge.ROOT = ROOT
    return bridge.download(name)


def status():
    print(
        remote("""print('exists',w.is_dir())
if w.is_dir():
 os.chdir(w)
 for log in ('worker','learn'):
  if Path(log+'.log').exists():
   print(log,Path(log+'.log').read_text(errors='replace')[-1100:])
 print(sorted(p.name for p in Path('.').glob('*.json'))[-20:])""")
    )


def launch(job):
    assert job in ("worker", "learn")
    print(
        remote(
            "os.chdir(w)\nimport subprocess\nsubprocess.run(['python3','-B','launch.py',"
            + repr(job)
            + "],check=True)"
        )
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "up":
        for p in a[1:]:
            upload(HERE / p)
    elif a[0] == "get":
        for name in a[1:]:
            data = download(name)
            (OUT / name).write_bytes(data)
            print(name, len(data), hashlib.sha256(data).hexdigest())
    elif a[0] == "launch":
        launch(a[1])
    else:
        status()
