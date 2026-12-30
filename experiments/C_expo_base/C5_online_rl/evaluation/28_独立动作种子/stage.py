"""仅同步本目录的补测入口。无启动、排队、修改主实验或部署后自动执行的逻辑。"""
import hashlib,ast,subprocess
from pathlib import Path
def script():
    p=Path(__file__).resolve().parent/'holdout.py'
    code=p.read_text()
    ast.parse(code)
    digest=hashlib.sha256(code.encode()).hexdigest()
    remote="""import hashlib,os,ast
from pathlib import Path
os.umask(0o077)
code=PAYLOAD
expected=DIGEST
ast.parse(code)
root=Path('/trisol/output/rsi-task5-holdout-1229v4')
assert root.resolve()==root
root.mkdir(exist_ok=True)
target=root/'holdout.py'
assert not target.is_symlink()
if not target.exists():
    with target.open('xb') as f:
        f.write(code.encode())
        f.flush()
        os.fsync(f.fileno())
assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
print('verified',expected)
""".replace('DIGEST',repr(digest)).replace('PAYLOAD',repr(code))
    return remote,digest
if __name__=='__main__':
    remote,digest=script()
    result=subprocess.run(['bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__','--','python3','-B','-c',remote],
                 capture_output=True,text=True,timeout=90)
    if result.returncode or ('verified '+digest) not in result.stdout:raise SystemExit('部署未确认，请核对目标文件，勿覆盖已有文件。')
    print('已核对入口，未启动评估。',digest)
