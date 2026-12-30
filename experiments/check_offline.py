"""在临时导出目录中复核实验代码。使用 CPU、NumPy 和 Pillow，不读取真实回放。"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import snapshot


def run(folder, *args):
    print("检查", folder.name, *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True)


def task5(output):
    short = output / "rsi-task5-libero3-1229"
    resume = output / "rsi-task5-libero3-300-1230"
    sys.path[:0] = [str(short), str(resume), str(output / "rsi-task5-q72-1217")]
    import train180 as t
    import qentry117 as prior
    import prepare300
    import disk300

    for path, digest in t.PINS.items():
        snapshot.check(t.digest(path) == digest, path)
    for name, digest in prior.PINS111.items():
        snapshot.check(t.digest(t.Q / name) == digest, name)
    for name, digest in t.read(t.PAIR / "矩阵.json")["pins_pair"].items():
        snapshot.check(t.digest(output / name) == digest, name)
    for name, digest in prepare300.PIN.items():
        if name.endswith(".py"):
            snapshot.check(t.digest(short / name) == digest, name)
    snapshot.check(t.ARMS == ("C",) and prepare300.SRC == short, "误用了双卡入口")
    t.recalibrate(prior)
    list(t.valid_code())
    t.fncode(t.build(prior))
    t.fncode(disk300.driver300(t, prior))
    snapshot.check(callable(disk300.override(t)), "磁盘接续驱动构建失败")
    state = dict(updates=0, completed_episodes=0, update_remainder=0, online_successes=0,
                 warmup_steps=0, eligible_steps=0)
    counts = {}
    for episode in range(1, 301):
        earned = t.settle(state, dict(complete=True, steps=152, success=False), 10, 1)
        state["updates"] += t.schedule(state, earned, 870)
        if episode in (10, 60, 120, 180, 210, 240, 270, 300):
            counts[episode] = state["updates"]
    snapshot.check(list(counts.values()) == [0, 150, 330, 510, 600, 690, 780, 870], counts)
    print("三卡版训练与磁盘接续的模拟更新次数", counts)


def main():
    snapshot.check(__debug__, "请勿使用 -O 关闭断言")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "export"
        run(snapshot.ROOT, "snapshot.py", "--export", str(root))
        task5(root / "output")
        for folder, targets in [
            ("history/任务1每10步动态引导-20261229", ["test_dynamic", "test_review"]),
            ("history/任务1事后重标注-20261224/relabel1227", ["test_round"]),
            ("history/任务5动作重标与Q软蒸馏-20261229", ["test_relabel"]),
            ("six_gpu/expo/holdout", ["test_holdout"]),
            ("six_gpu/demo", ["checks.Tests.test_" + name for name in
                              ("immutable", "launch", "snippets", "queue", "success")]),
        ]:
            run(root / folder, "-m", "unittest", *targets)
        # 只重建不需要权重的分支，并与发布时的文件清单逐字节比较。
        for group in ("qstudy", "same621"):
            run(root / "six_gpu" / group, "build.py")
        pinned = json.loads((snapshot.ROOT / "snapshot.json").read_bytes())["files"]
        for name, digest in pinned.items():
            if name.startswith("six_gpu/") and "/bundle/" in name:
                snapshot.check(snapshot.sha((root / name).read_bytes()) == digest, name)
        print("离线检查通过。")


if __name__ == "__main__":
    main()
