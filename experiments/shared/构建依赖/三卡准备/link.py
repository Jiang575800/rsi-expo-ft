"""本轮独立的请求、响应和回执。复用上一版只读模型调用与传输接口。"""

import sys, json, os, time, zipfile, io, binascii
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "任务1三阶段Agent-20261228"
sys.path.insert(0, str(OLD))
import agents as ag, deploy as dp, live, label
from concurrent.futures import ThreadPoolExecutor

os.umask(0o077)
NAME = "rl1229three"
OUT = HERE / "回执"
OUT.mkdir(exist_ok=True)
dp.dl.cmd[4] = "__RSI_JOB_TRIAL__"
dp.dl.cmd[6] = "__RSI_TEAM_TEACHER__"
dp.NAME = NAME
dp.ROOT = dp.dl.root + "/" + NAME
ag.LOG = live.LOG = label.LOG = dp.OUT = OUT
ag.LIMIT = 140


def grounded_plan():
    # 保留第一轮拆分和拒绝，使用任务定义消除 it 的指代歧义。
    try:
        return first_plan()
    except AssertionError:
        p = json.loads((OUT / "calls/planner/01_split.json").read_text())["output"]
        reject = json.loads((OUT / "calls/planner/02_confirm.json").read_text())[
            "output"
        ]
        assert reject["action"] == "reject"
    goal = "(And (Close wooden_cabinet_1_top_region) (On akita_black_bowl_1 wooden_cabinet_1_top_side))"
    task = [
        "请依据下列 LIBERO 任务 1 的正式 BDDL 目标澄清主令中 it 的指代。主令 "
        + ag.MAIN,
        "目标 "
        + goal
        + "。top_region 为上层抽屉，top_side 为柜体顶面。上一轮初稿与词表核对结果 "
        + ag.pack([p, reject]).decode(),
        "独立给出与目标一致的两条英文子命令及中文可观察完成条件，请使用 match_commands 检查词表。",
    ]
    p = ag.call(
        "planner",
        "03_ground",
        task,
        ag.obj(
            action=ag.enum("match_commands"),
            first=ag.S,
            second=ag.S,
            first_done=ag.S,
            second_done=ag.S,
        ),
    )
    task += [
        "修正后方案 " + ag.pack(p).decode(),
        "match_commands 返回 "
        + ag.pack({k: ag.MENU[k] for k in ("PUT", "CLOSE")}).decode()
        + "。核对修正方案与正式目标，按执行顺序返回词表编号和可观测的验收条件，有冲突就拒绝。",
    ]
    ok = ag.call(
        "planner",
        "04_verify",
        task,
        ag.obj(
            action=ag.enum("accept", "reject"),
            first=ag.enum("PUT", "CLOSE"),
            second=ag.enum("PUT", "CLOSE"),
            first_done=ag.S,
            second_done=ag.S,
        ),
    )
    assert (ok["action"], ok["first"], ok["second"]) == ("accept", "CLOSE", "PUT")
    result = dict(menu=ag.MENU, plan=ok, generated=p, tool="match_commands", goal=goal)
    ag.save(OUT / "plan.json", result)
    return result


first_plan = ag.plan
ag.plan = grounded_plan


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
                time.sleep(2**attempt)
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
        print("已写入三卡独立方案")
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
