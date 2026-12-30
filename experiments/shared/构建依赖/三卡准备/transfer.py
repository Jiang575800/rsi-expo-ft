"""通过 Trisol 登录会话在仅限本任务的目录之间传送文件，逐块验证摘要。"""

import os, sys, pty, select, time, hashlib, base64, subprocess as sp, json, io, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from link import dp

WORK = Path(__file__).resolve().parents[2]
WORK.mkdir(mode=0o700, exist_ok=True)
old = dp.dl.cmd.copy()
old[4], old[6] = "__RSI_JOB_PRIMARY__", "__RSI_TEAM_PRIMARY__"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def invoke(cmd, code, data=None):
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
            if data is not None and b"RSIREADY" in a:
                view = memoryview(base64.b64encode(data))
                while view:
                    if not select.select([], [m], [], 45)[1]:
                        raise TimeoutError()
                    view = view[os.write(m, view[:4096]) :]
                data = None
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


def download(src):
    r = invoke(
        old,
        "import base64,hashlib,os,io,zipfile\nfrom pathlib import Path\nos.chdir('/trisol/output')\n"
        + src
        + """
print('RSIDATA',hashlib.sha256(data).hexdigest(),base64.b64encode(data).decode(),'RSIDONE')
""",
    )
    h, b = r.split(b"RSIDATA ", 1)[1].split(b" ", 1)
    raw = base64.b64decode(b.split(b" RSIDONE")[0], validate=True)
    assert digest(raw).encode() == h
    return raw


def config():
    raw = download("""
p=Path('rsi-task2-sol-1209')
h=Path('rsi-holdout-1212')
e=Path('rsi-task1-zero-api-1213/后续阶段')
c=Path('rsi-next-task5-prep-1210/mixed-sft-holdout-30/code')
files=[p/n for n in ['assets.py','pi05-lock.json','runtime/headless-requirements.txt','runtime/libero-config/config.yaml']]+[h/n for n in ['task1.json','receipt.json','任务1准备.py','task1-transfer/tensor-verification.json']]+[e/('task1_zero_api'+n+'.py') for n in ('','_core','_metrics')]+[Path('rsi-guide-single-1221/v1/rsi_single.py'),c/'train_pi_robo.py']
for d in ['expo_ft','configs','scripts/libero_v3','scripts/libero_v4']:
 files+=list((c/d).rglob('*.py'))
if (c/'scripts/__init__.py').exists():files.append(c/'scripts/__init__.py')
b=io.BytesIO()
with zipfile.ZipFile(b,'w',8) as z:
 for f in sorted(set(files)):
  assert not f.is_symlink() and b'sk-proj-' not in f.read_bytes()
  z.write(f)
data=b.getvalue()
""")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.testzip() is None
        assert (
            digest(z.read("rsi-holdout-1212/receipt.json"))
            == "7a48496f0702427d834a5be080c6e0a02ea185575cee23ff94df888b4ddc57ed"
        )
        print(len(z.namelist()), len(raw), digest(raw))
    (WORK / "config.zip").write_bytes(raw)


def upload(file, data):
    h = digest(data)
    code = f"""import os,sys,tty,hashlib,base64
from pathlib import Path
os.umask(0o077)
root=Path('/trisol/output/transfer1229')
root.mkdir(exist_ok=True)
p=root/{file!r}
tty.setraw(0)
print("RSIREADY",flush=True)
b=bytearray()
n={(len(data) + 2) // 3 * 4}
while len(b)<n:
 s=os.read(0,min(65536,n-len(b)))
 if not s:raise EOFError()
 b.extend(s)
raw=base64.b64decode(b,validate=True)
assert hashlib.sha256(raw).hexdigest()=={h!r}
if not p.exists():
 with p.open('xb') as f:f.write(raw)
assert hashlib.sha256(p.read_bytes()).hexdigest()=={h!r}
print('RSIDONE',{h!r},flush=True)
"""
    r = invoke(dp.dl.cmd, code, data)
    assert h.encode() in r


def retry(fn):
    for k in range(6):
        try:
            return fn()
        except Exception as e:
            print("重试", type(e).__name__, str(e)[:200], flush=True)
            if k == 5:
                raise
            time.sleep(2 + k)


size = 199956750
bs = 4 * 1024**2


def piece(i):
    path = WORK / ("lora-%03d" % i)
    if not path.exists():
        raw = retry(
            lambda: (
                download(f"""with open('rsi-holdout-1212/task1-transfer/lora.npz','rb') as f:
 f.seek({i * bs})
 data=f.read({bs})""")
            )
        )
        assert len(raw) == min(bs, size - i * bs)
        path.write_bytes(raw)
        print("已取", i, flush=True)
    if "relay" in sys.argv and not path.with_suffix(".ok").is_file():
        retry(lambda: upload(path.name, path.read_bytes()))
        path.with_suffix(".ok").write_text(digest(path.read_bytes()))
        print("已传", i, flush=True)


if __name__ == "__main__":
    if "config" in sys.argv:
        retry(config)
    if "up" in sys.argv:
        for f in ["config.zip"]:
            retry(lambda: upload(f, (WORK / f).read_bytes()))
            print("校验通过", f)
    if "down" in sys.argv or "relay" in sys.argv:
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(piece, range((size + bs - 1) // bs)))
        print("完成")
