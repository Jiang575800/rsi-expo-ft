"""只为冻结组复算 E085。使用原始转移与原算法，独立保存，绝不接续三组队列。"""
import ast
import concurrent.futures
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import accept180
import queue180
import status180
import train180 as t
from train180 import R, check, digest, read, store

BASE = R / "runs/freeze"
OUT = R / "replay85"
RUN = OUT / "runs/freeze"
FIRST, LAST = 10428, 14709
SOURCE_HASH = "836a9df34c9e674baf8c7d6beefeafbca4b67266871835f3a3b8c6af5681b3e1"
EXPECTED_TRAIN = "9dbf73408de0872e6b1d9a603f374ced42a9d7faffe41997d004f677c4622789"
RECORDS = []
ACTIONS = []


def source():
    check(R == Path("/trisol/output/rsi-task5-online180-1229"), "目录")
    check(digest(R / "train180.py") == EXPECTED_TRAIN, "入口")
    check(digest(BASE / "episodes.jsonl") == SOURCE_HASH, "原记录变化")
    rows = list(map(json.loads, (BASE / "episodes.jsonl").read_bytes().splitlines()))
    check(len(rows) == 85 and [x["completed_episodes"] for x in rows] == list(range(1, 86)), "原回合")
    check([(x["step"], x["updates"]) for x in (rows[59], rows[84])] == [(FIRST, 216), (LAST, 323)], "起止点")
    check(read(BASE/"proof-10428.json")["host"] == digest(BASE/"host-10428.json"), "起点 host")
    check(all((R / name).is_file() for name in ("PAUSE", "STOP")), "原队列须保持停用")
    q = read(R/"queue-status.json")
    check(q["pid"] == 1455457 and q["arm"] == "freeze" and q["phase"] == "异常退出", "原队列状态")
    check(all(status180.process_exists(p) is False for p in (1455457, 1455460)), "原进程尚在")
    check(all(not (R/"runs"/a).exists() for a in ("original", "expert")), "后续组已启动")
    check(OUT.resolve() == OUT and BASE.resolve() == BASE, "符号链接")
    RECORDS[:] = rows


def idle():
    raw = subprocess.check_output(["nvidia-smi", "-i", "0,1", "--query-gpu=index,uuid,memory.used",
                                   "--format=csv,noheader,nounits"], text=True)
    cards = {int(i): (u.strip(), int(m)) for i, u, m in (r.split(",") for r in raw.splitlines())}
    check([cards[k][0] for k in (0, 1)] == queue180.GPUS, "物理卡")
    check(max(cards[k][1] for k in (0, 1)) < 512, "原双卡未空闲")
    check(shutil.disk_usage(R).free > 110 * 2**30, "空间不足")


def prepare():
    RUN.mkdir(parents=True, exist_ok=False)
    for name in ("initial.json", "proof-10428.json", "host-10428.json", "v4-host-settings.json"):
        shutil.copyfile(BASE/name, RUN/name)
    for name in ("checkpoints/10428", "eval-E060"):
        shutil.copytree(BASE/name, RUN/name)
    old_ck = BASE / "checkpoints/10428"
    for f in old_ck.rglob("*"):
        if f.is_file():
            dest = RUN/"checkpoints/10428"/f.relative_to(old_ck)
            check(dest.stat().st_size == f.stat().st_size, "模型断点副本")
    (RUN/"episodes.jsonl").write_bytes(b"".join((BASE/"episodes.jsonl").read_bytes().splitlines(keepends=True)[:60]))
    dest = RUN/"checkpoints/buffers"
    dest.mkdir()
    def copy_one(i):
        name = f"{i:012d}.pkl"
        p = BASE/"checkpoints/buffers"/name
        check(not p.is_symlink(), "转移不是原文件")
        data = p.read_bytes()
        check(len(data) > 0, "转移为空")
        if i <= FIRST:
            with (dest/name).open("xb") as out:
                out.write(data)
        return hashlib.sha256(data).digest()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        hashes = list(pool.map(copy_one, range(1, LAST+1)))
    (OUT/"transition-digests.bin").write_bytes(b"".join(hashes))
    store(OUT/"source.json", dict(episodes=SOURCE_HASH, transitions=digest(OUT/"transition-digests.bin"),
                                 start=FIRST, stop=LAST, checkpoint=10428, train=EXPECTED_TRAIN,
                                 replay=digest(Path(__file__)), target_episode=85))
    queue180.ready(RUN)


class ReplayEpisode:
    """用原始转移替换训练环境，评估仍由原环境执行。"""
    def __init__(self, config, *, split, seed):
        self.index = seed - 842
        check(split == "train" and self.index == 60 + len(ACTIONS) and self.index < 85, "训练局序")
        self.row = RECORDS[self.index]
        self.last_init_id = self.row["init_id"]
        self.main_command = self.row["main_command"]
        self.max_episode_steps = 200

    def close(self):
        pass


def replay_episode(env, sample, replan_steps, budget, episode_id, record, **kw):
    import cloudpickle
    import numpy as np
    check(replan_steps == 5 and budget == 200 and not kw.get("decide") and not kw.get("archive"), "回放方式")
    d = env.row
    check(d["complete"] and not d["decisions"] and not d["budget_cut_steps"], "原回合未完结")
    begin, end = RECORDS[env.index - 1]["step"], d["step"]
    check(end - begin == d["steps"] and FIRST <= begin < end <= LAST, "回放边界")
    hashes = (OUT/"transition-digests.bin").read_bytes()
    unequal, worst, plans = 0, 0., 0
    for j, step in enumerate(range(begin+1, end+1)):
        raw = (BASE/"checkpoints/buffers"/f"{step:012d}.pkl").read_bytes()
        check(hashlib.sha256(raw).digest() == hashes[(step-1)*32:step*32], "原回放变化")
        row = cloudpickle.loads(raw)
        obs = row["observations"]
        check(obs["prompt"] == env.main_command and obs["rsi_task_id"] == 0, "回放任务")
        check(bool(row["dones"]) == (step == end), "回放终点")
        if j % 5 == 0:
            # 用原观测运行策略，按原顺序消耗动作随机键。只将原记录插入训练池。
            plan = np.asarray(sample({k:v for k,v in obs.items() if k != "rsi_task_id"}))
            check(plan.shape[0] >= 5 and plan.shape[1:] == (7,) and np.isfinite(plan).all(), "动作计划")
            plans += 1
        proposal = np.clip(plan[j%5], -1, 1).astype(np.float32)
        delta = float(np.max(np.abs(proposal - row["actions"])))
        unequal += int(delta != 0)
        worst = max(worst, delta)
        record(row)
    check(row["end_reason"] == d["end_reason"] and bool(row["terminated"] and row["rewards"] > 0) == d["success"], "末步")
    ACTIONS.append(dict(episode=env.index+1, transitions=d["steps"], plans=plans, unequal=unequal, max_delta=worst))
    store(OUT/"actions.json", ACTIONS)
    return dict(episode=episode_id, steps=d["steps"], complete=True, success=d["success"],
                decisions=[], main_command=env.main_command, end_reason=d["end_reason"])


def driver85(prior):
    f = t.build(prior)
    # 仅修改这一轮的停止点和采集来源，不改优化器、更新逻辑、抽样或评估。
    rename = {"LiberoProEnv":"environment85", "collect_episode":"collect85",
              "training_budget_reached":"finished85"}
    hits = {k:0 for k in rename}
    end = []
    for n in ast.walk(f):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in rename:
            hits[n.func.id] += 1
            n.func.id = rename[n.func.id]
        if isinstance(n, ast.Constant) and n.value == 180:
            end.append(n)
    check(list(hits.values()) == [1, 1, 2] and len(end) == 1, "停止点结构")
    end[0].value = 85
    marks = [i for i, n in enumerate(f.body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and getattr(n.value.func, "id", "") == "boundary110" and getattr(n.value.args[0], "value", "") == "final"]
    check(len(marks) == 1, "终测入口")
    # E085 只做种子 42 的配对评估。跳过原定 180 局训练末另做的种子 842 评估和汇总。
    f.body = f.body[:marks[0]+1]
    return f


def finished85(state, *args, **kwargs):
    check(state["completed_episodes"] <= 85 and state["step"] <= LAST, "不能超过 E085")
    return state["completed_episodes"] == 85


def recipe85(arm):
    args = t.recipe(arm)
    i = args.index("--output_dir="+str(R/"runs"))
    args[i] = "--output_dir="+str(OUT/"runs")
    return args


def worker():
    # 将 train180 的输出根目录、专用停止标志隔离。仍用其冻结规则、断点和固定评估。
    code = inspect.getsource(t.train)
    code = t.once(code, "mark='E180'", "mark='E085'")
    code = t.once(code, "eval=['U000','U032','E060','E120','E180']", "eval=['E085']")
    code = t.once(code, "scope = dict(vars(driver),", "scope = dict(vars(driver),environment85=Env85,collect85=Replay85,finished85=Done85,")
    code = t.once(code, "if mark is None:", """if tag=='initial':
                check((ep,u,s['step'])==(60,216,10428), '恢复点错误')
                store(R/'restored.json',dict(episode=ep,updates=u,step=s['step'],proof=proof))
                return
            if tag=='final':
                check((ep,u,s['step'])==(85,323,14709) and not s['pending110'], '终点错误')
            if mark is None:""")
    ns = dict(vars(t), R=OUT, __file__=__file__, recipe=recipe85, build=driver85,
              Env85=ReplayEpisode, Replay85=replay_episode, Done85=finished85)
    exec(compile(code, "<E085>", "exec"), ns)
    return ns["train"]


def compare():
    rows = list(map(json.loads, (RUN/"episodes.jsonl").read_bytes().splitlines()))
    check(60 <= len(rows) <= 85, "局数")
    exact = draws = 0
    largest = {"filter_grad_norm":0., "filter_loss":0.}
    diffs = []
    for index, (before, after) in enumerate(zip(RECORDS[60:], rows[60:]), 61):
        for k in set(before) | set(after):
            if k not in ("performance", "outer_updates", "episode"):
                check(before[k] == after[k], f"第 {index} 局 {k} 不同")
        check(len(before["outer_updates"]) == len(after["outer_updates"]) == before["updates_this_episode"], "更新数")
        for o, n in zip(before["outer_updates"], after["outer_updates"]):
            keys = set(o) | set(n)
            check(all(o[k] == n[k] for k in keys - {"outer_seconds", *largest}), "抽样或更新记录不同")
            draws += 1
            if all(o[k] == n[k] for k in largest):
                exact += 1
            else:
                diffs.append(o["update"])
            for key in largest:
                largest[key] = max(largest[key], abs(o[key] - n[key]))
    actions = read(OUT/"actions.json")[:len(rows)-60] if (OUT/"actions.json").exists() else []
    return dict(episodes=len(rows), samples_matched=draws, diagnostics_matched=exact, different=diffs, max_delta=largest,
                steps=sum(x["transitions"] for x in actions), action_differences=sum(x["unequal"] for x in actions),
                action_max_delta=max((x["max_delta"] for x in actions),default=0))


def certify():
    report = compare()
    check(report["episodes"] == 85 and report["samples_matched"] == 107 and report["steps"] == LAST-FIRST, "复算计数")
    stamp = read(RUN/"proof-14709.json")
    host = read(RUN/"host-14709.json")
    check(stamp["host"] == digest(RUN/"host-14709.json") and not host["pending110"], "主机状态校验")
    check(host["optimizer_updates"] == RECORDS[-1]["optimizer_updates"] and host["step"] == LAST and
          host["completed_episodes"] == 85 and host["updates"] == 323, "优化器计数")
    check(stamp["actor"] == read(BASE/"initial.json")["actor"], "冻结权重")
    check((RUN/"checkpoints/14709/_CHECKPOINT_METADATA").is_file(), "模型")
    check(all((RUN/"checkpoints/14709"/part/"_METADATA").is_file() for part in ("params","agent")), "断点")
    check({p.name for p in (RUN/"checkpoints/buffers").glob("*.pkl")} == {f"{i:012d}.pkl" for i in range(1,LAST+1)}, "转移数")
    done = read(RUN/"eval-E085/complete.json")
    check(done["proof"] == {k:v for k,v in stamp.items() if k != "host"} and
          done["episodes"] == 85 and done["updates"] == 323, "评估指纹")
    result = {}
    for label in ("U000","U032","E060","E085"):
        run = RUN if label == "E085" else BASE
        n = {"U000":0,"U032":32,"E060":216,"E085":323}[label]
        wins, detail = accept180._evaluate(run, label, "expo", n)
        result[label] = dict(detail, 初态=sorted(wins), 更新=n)
    base, _ = accept180._evaluate(RUN,"E085","base",323)
    check(done["scores"] == {"base":len(base),"expo":result["E085"]["成功"]}, "评估成绩")
    store(OUT/"verified85.json",dict(说明="第 60 局断点和原始转移复算，原第 85 局没有权重指纹",
          复算核对=report, EXPO=result, 优化器=host["optimizer_updates"], 预热成功=RECORDS[9]["online_successes"],
          训练成功=host["online_successes"], 模型步=LAST, 评估种子=42, 原始记录=SOURCE_HASH))


def launch(lock):
    check(not OUT.exists(), "已存在复算目录，不重复启动")
    idle()
    OUT.mkdir(mode=0o700)
    with (OUT/"supervisor.log").open("xb") as out:
        p = subprocess.Popen([sys.executable,"-B","-u",__file__,"supervise",str(lock.fileno())],
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(lock.fileno(),), cwd=R)
    print("复算监督进程", p.pid)


def supervise(lock):
    def stage(label, child=None, code=None):
        store(OUT/"status.json",dict(phase=label,pid=os.getpid(),child=child,code=code,time=time.time()))
    stage("准备第六十局断点")
    try:
        prepare()
        idle()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", EXPO_FSDP_DEVICES="2", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   MUJOCO_EGL_DEVICE_ID="1", TRAIN_KEY="842", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   NUMBA_NUM_THREADS="1",WANDB_MODE="disabled",WANDB_DISABLED="true",ARM="freeze",PYTHONDONTWRITEBYTECODE="1")
        with (OUT/"worker.log").open("xb") as out:
            p = subprocess.Popen(["bash",str(t.B/"task5-env.sh"),__file__,"worker"],env=env,cwd=R,
                stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            while True:
                stage("复算与评估",p.pid)
                try:
                    rc=p.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if rc:
            stage("复算进程退出",code=rc)
            return
        stage("核对")
        certify()
        stage("已完成",code=0)
    except BaseException:
        stage("核对未通过")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    os.umask(0o077)
    source()
    mode=sys.argv[1]
    if mode == "worker":
        worker()("freeze", True)
    elif mode == "supervise":
        with os.fdopen(int(sys.argv[2]),"rb") as lock:
            check(os.path.samestat(os.fstat(lock.fileno()), (R/"queue.lock").stat()), "队列锁")
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervise(lock)
    elif mode in ("check", "start"):
        with (R/"queue.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prior=t.deps()
            t.fncode(driver85(prior))
            worker()
            check(recipe85("freeze").count("--output_dir="+str(OUT/"runs")) == 1, "输出路径")
            idle()
            print("核验通过")
            if mode=="start":
                launch(lock)
    else:
        raise ValueError("仅允许专用复算模式")
