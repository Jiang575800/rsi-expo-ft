"""三卡准备完成后启动训练、真实教师服务和本地独立复核，按作业编号限制访问。"""

from pathlib import Path
import json, time, sys, subprocess as sp, fcntl, os
from link import dp, HERE, OUT, get, start
import serve, collect, verify_rl, replay_rl


def ready():
    assert dp.dl.cmd[4] == "__RSI_JOB_TRIAL__" and dp.dl.cmd[6] == "__RSI_TEAM_TEACHER__"
    from transfer import WORK

    print("等待本次三卡容器就绪及已核验的混合 SFT 参数传输", flush=True)
    while not all((WORK / f"lora-{i:03d}.ok").exists() for i in range(48)):
        if (OUT / "STOP").exists():
            raise RuntimeError("本地暂停")
        time.sleep(10)
    for tick in range(420):
        try:
            out = dp.remote("""needed=['cycle.py','run1.py','rules.py','lease.py','optimize.py','plan.json','reconstruction.json']
missing=[f for f in needed if not (w/f).is_file()]
flags={'missing':missing,'running':(w/'run1.log').exists(),'done':(w/'done.json').exists(),'stop':(w/'STOP').exists()}
print('STAGE '+json.dumps(flags))""")
            status = json.loads(
                next(s[6:] for s in out.splitlines() if s.startswith("STAGE "))
            )
        except (RuntimeError, sp.TimeoutExpired, StopIteration) as e:
            if tick % 10 == 0:
                print("等待容器可执行", type(e).__name__, flush=True)
        else:
            if tick % 5 == 0:
                print(status, flush=True)
            if status["stop"]:
                raise RuntimeError("用户暂停")
            if not status["missing"]:
                return status
        time.sleep(20)
    raise TimeoutError("三卡资源准备超时")


def process():
    state = ready()
    p = json.loads(get("reconstruction.json").read_bytes())
    assert (
        p["tensors"] == 71
        and p["previous"]
        == "654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775"
    )
    assert (
        p["receipt"]
        == "7a48496f0702427d834a5be080c6e0a02ea185575cee23ff94df888b4ddc57ed"
    )
    assert (
        p["lora"] == "b18fbcc9f333fe12750849d5fa80342278079b2b56f0de1400c9d5ddc58dea4c"
    )
    if not state["running"] and not state["done"]:
        start("run1")
    if not state["done"]:
        serve.run()
    for k in ["done.json", "verified.zip"]:
        get(k)
    summary, report, traj = verify_rl.verify()
    print("仿真双路复核通过", summary["scores"], summary["optimizers"], flush=True)
    replay_rl.make()
    sp.run(["node", "check_replay.js"], check=True, cwd=HERE)
    collect.fetch()
    assert (
        summary["weights"]
        == json.loads((OUT / "联合权重复核.json").read_bytes())["sha256"]
    )
    assert json.loads((OUT / "weights.json").read_bytes())["marks"] == report["marks"]
    print("归档通过", summary["archive"], flush=True)
    if "--release" in sys.argv:
        print(
            dp.remote(f"""proof=json.loads((w/"done.json").read_bytes())
assert proof['archive']=={summary["archive"]!r} and proof['weights']=={summary["weights"]!r}
(w/'RETRIEVED').touch()
print('本次三卡结果已完整取回，释放资源')"""),
            flush=True,
        )


if __name__ == "__main__":
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process()
