"""只读提取两组成功回合的控制信号与指间距变化。无需渲染、神经网络或训练。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickletools
import hashlib
import json
import h5py
import numpy as np

def read_step(i):
    # 只提取记录尾部的定长数组与标量，忽略图像，不执行 pickle。
    with (run/"checkpoints"/"buffers"/f"{i:012d}.pkl").open("rb") as f:
        f.seek(-512, 2)
        tail = f.read()
    ops = list(pickletools.genops(tail[tail.index(b"\x8c\x05state"):]))
    arrays = [np.frombuffer(v, dtype="<f4") for op,v,k in ops if op.name=="BYTEARRAY8"]
    assert [a.size for a in arrays]==[8,7] and all(np.isfinite(a).all() for a in arrays)
    names = {v:j for j,(op,v,k) in enumerate(ops) if op.name=="SHORT_BINUNICODE"}
    reward = ops[names["rewards"]+2][1]
    done = ops[names["dones"]+2][0].name
    assert done in ("NEWFALSE","NEWTRUE")
    return arrays[0],arrays[1],reward,done=="NEWTRUE"

def runs(flags):
    z = np.diff([0]+[int(x) for x in flags]+[0])
    return list(zip(np.where(z==1)[0].tolist(),(np.where(z==-1)[0]-1).tolist()))

def metrics(actions,states):
    d = np.linalg.norm(np.diff(actions[:,:3],axis=0),axis=1)
    delta = np.linalg.norm(np.diff(states[:,:3],axis=0),axis=1)
    g = (actions[:,6]>0).astype(int)
    switches = (np.flatnonzero(np.diff(g))+2).tolist()
    return dict(步数=len(actions),平移动作相邻差均值=float(np.mean(d)),夹爪符号切换步=switches,
                末端路径长度=float(np.sum(delta)),平移动作边界步=int(np.sum((abs(actions[:,:3])>=0.99999).any(1))),
                平移动作相邻差分块均值=[float(x.mean()) for x in [d[4::5],d[np.arange(len(d))%5!=4]]],
                低位移窗口起点=(np.flatnonzero(np.convolve(delta,np.ones(5),"valid")<0.005)).tolist())

def swings(width,gap):
    """沿指间距跟踪局部极值。反向走满 gap 才确认一个新方向，首次显著运动也计一次。"""
    lo=hi=width[0]
    last=0
    n=0
    for x in width[1:]:
        lo,hi=min(lo,x),max(hi,x)
        if last!=1 and x-lo>=gap:
            n+=1
            last=1
            hi=x
        elif last!=-1 and hi-x>=gap:
            n+=1
            last=-1
            lo=x
    return n

def record(arm,j,states,actions):
    width=(states[:,-2]-states[:,-1])*1000.
    assert np.isfinite(width).all() and width.min()>-5 and width.max()<100
    flips=np.flatnonzero(np.diff((actions[:,6]>0).astype(int)))+1
    out=metrics(actions,states)
    out.pop("低位移窗口起点")
    out.update(来源=arm,序号=j,动作散列=hashlib.sha256(actions.tobytes()).hexdigest(),
               间距运动段数={str(k):swings(width,k) for k in [5,10,15,20]},
               强换向数=sum(int(min(abs(actions[i-1,6]),abs(actions[i,6]))>=.5) for i in flips))
    print("DATA",json.dumps(out,ensure_ascii=False),flush=True)

task=json.loads(Path("baseline-180/task.json").read_text())["tasks"][0]
with h5py.File(task["demo_path"],"r") as f:
    offset=int("macros_image_convention" in f["data"].attrs)
    for j in task["demo_ids"]:
        t=f["data"][f"demo_{j}"]
        actions=np.asarray(t["actions"][offset:],np.float32)
        obs=t["obs"]
        states=np.concatenate([obs["ee_states"][:],obs["gripper_states"][:]],axis=1)[:len(actions)].astype(np.float32)
        record("示范",j,states,actions)
with ThreadPoolExecutor(max_workers=8) as pool:
    for arm,source in [("baseline-180","原双关"),("baseline-frozen-vla-180","冻结")]:
        run=Path(arm)/"runs"/"baseline"
        for i,row in enumerate(map(json.loads,(run/"episodes.jsonl").read_text().splitlines())):
            if not row["success"]:
                continue
            seq=list(pool.map(read_step,range(row["step"]-row["steps"]+1,row["step"]+1)))
            s,a,r,d=map(np.asarray,zip(*seq))
            assert r[-1]==1 and d[-1] and not (r[:-1].any() or d[:-1].any())
            record(source,i+1,s,a)
