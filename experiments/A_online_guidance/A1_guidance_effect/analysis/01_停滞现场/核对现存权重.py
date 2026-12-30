"""只读复核原有参数摘要，使用项目 checkpoint_sha256 的相同排序和序列化。"""

import json
import subprocess
from pathlib import Path

program = """from pathlib import Path
import hashlib,json,os,time
os.nice(12)
p = Path('/trisol/output/rsi-holdout-1212/task1-transfer/params')
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as fp:
  while True:
   piece=fp.read(4*1024*1024)
   if not piece:break
   h.update(piece)
   time.sleep(0.012)
 return h.hexdigest()
files=sorted(f for f in p.rglob('*') if f.is_file())
items=[(f.relative_to(p).as_posix(),digest(f)) for f in files]
print('CHECK',json.dumps(dict(path=str(p),count=len(items),bytes=sum(f.stat().st_size for f in files),weights=hashlib.sha256(json.dumps(items,separators=(',',':')).encode()).hexdigest(),manifest=digest(p.parents[1]/'task1.json'))))
"""
if __name__ == "__main__":
    cmd = ["bohr", "trisol", "train", "exec", "__RSI_JOB_PRIMARY__", "--team", "__RSI_TEAM_PRIMARY__", "--", "python3", "-B", "-c"]
    raw = subprocess.check_output(cmd + [program], timeout=225, text=True)
    row = json.loads(next(x[6:] for x in raw.splitlines() if x.startswith("CHECK ")))
    ref = json.loads(
        Path(
            "../../../../raw/data/RSI在线引导2026-12-19/零API/运行核验.json"
        ).read_text()
    )
    assert row["weights"] == ref["weights"] and row["path"] == ref["checkpoint_path"]
    assert (
        row["manifest"]
        == "fe0914989b5e1304428e310dffece57b55c37d012d48cd663a91b25147210406"
    )
    print(row)
    Path("权重只读核验.json").write_text(json.dumps(row, indent=2))
