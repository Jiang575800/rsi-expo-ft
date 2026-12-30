"""只读提取原局本体状态、实际动作和终止位。"""
import json, pickletools, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

out=Path(__file__).resolve().parent
run=Path("baseline-180/runs/baseline")
def read_step(i):
    # 只提取记录尾部的定长数组与标量，忽略图像，不执行 pickle。
    with (run / "checkpoints" / "buffers" / f"{i:012d}.pkl").open("rb") as f:
        f.seek(-512, 2)
        tail = f.read()
    ops = list(pickletools.genops(tail[tail.index(b"\x8c\x05state") :]))
    arrays = [
        np.frombuffer(v, dtype="<f4") for op, v, k in ops if op.name == "BYTEARRAY8"
    ]
    assert [a.size for a in arrays] == [8, 7] and all(
        np.isfinite(a).all() for a in arrays
    )
    names = {v: j for j, (op, v, k) in enumerate(ops) if op.name == "SHORT_BINUNICODE"}
    reward = ops[names["rewards"] + 2][1]
    done = ops[names["dones"] + 2][0].name
    assert done in ("NEWFALSE", "NEWTRUE")
    return arrays[0], arrays[1], reward, done == "NEWTRUE"


plan=json.loads((out/'plan.json').read_text())
log=list(map(json.loads,(run/'episodes.jsonl').read_text().splitlines()))
data={}
with ThreadPoolExecutor(12) as pool:
    for entry in {x['j']:x for x in plan}.values():
        j=entry['j']
        row=log[j-1]
        assert row['success'] and row['init_id']==entry['init']
        block=list(pool.map(read_step,range(row['step']-row['steps']+1,row['step']+1)))
        states,actions,r,d=map(np.asarray,zip(*block))
        assert hashlib.sha256(actions.tobytes()).hexdigest()==entry['sha']
        assert r[-1]==1 and d[-1] and not (r[:-1].any() or d[:-1].any())
        data[f's{j}']=states
        data[f'a{j}']=actions
        print(time.ctime(),j,row['steps'],entry['sha'])
assert len(data)==54
np.savez(out/'original.npz',**data)
print('OK')
