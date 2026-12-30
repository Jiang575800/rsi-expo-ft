"""仅传送本次编写的 Python 文件，旧文件内容不一致时退出。"""
from pathlib import Path
import hashlib
import subprocess
import sys
import ast

root = Path(__file__).resolve().parent
allowed = {'queue180.py','train180.py','accept180.py','status180.py','hold.py'}
bundle = {}
for name in sys.argv[1:]:
    assert name in allowed and not (root/name).is_symlink()
    src = (root/name).read_text()
    ast.parse(src)
    bundle[name] = (src,hashlib.sha256(src.encode()).hexdigest())
assert bundle
code = """from pathlib import Path
import os, hashlib
os.umask(0o077)
d = Path('/trisol/output/rsi-task5-libero3-1229')
assert d.resolve()==d
d.mkdir(exist_ok=True)
for name,(src,sha) in BUNDLE.items():
    p = d/name
    assert not p.is_symlink()
    if not p.exists():
        with p.open('xb') as f:
            f.write(src.encode())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha, name
    print(name,sha,flush=True)
""".replace('BUNDLE',repr(bundle))
p = subprocess.run(['bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__',
                    '--','python3','-B','-c',code],capture_output=True,text=True,timeout=80)
for name,(_,sha) in bundle.items():
    if p.returncode or (name+' '+sha) not in p.stdout:
        sys.exit('传输或摘要核验失败 '+name+' '+p.stderr[-240:])
    print(name,sha)

