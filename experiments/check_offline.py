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


def check_exports(parent):
    """逐版导出，检查入口、汇总表、配置模板和部署范围。使用虚构的站点编号。"""
    index = json.loads((snapshot.ROOT / "snapshot.json").read_bytes())
    template = json.loads((snapshot.ROOT / "site.example.json").read_bytes())
    settings = parent / "sample.json"
    settings.write_text(json.dumps({key: str(1000 + i) for i, key in enumerate(template)}))
    for code in index["packages"]:
        dest = parent / code
        spec = snapshot.manifest(index, code)
        run(snapshot.ROOT, "snapshot.py", "--experiment", code,
            "--settings", str(settings), "--export", str(dest))
        if code in ("C1.4", "C2"):
            run(dest / code, "analysis/verify.py")
        if code == "C0":
            run(dest / code, "train/run.py", "plan")
            run(dest / code, "analysis/verify.py")
            for name in spec["sources"]:
                snapshot.check(snapshot.sha((dest / name).read_bytes()) == index["files"][name], name)
            snapshot.check((dest / code / "README.md").is_file(), "缺少五任务说明")
        for name in spec["entrypoints"]:
            if name.startswith("runtime/"):
                name = "output/" + name.removeprefix("runtime/")
            snapshot.check((dest / name).is_file(), f"{code} 缺导出入口 {name}")
        for name, digest in spec["reports"].items():
            if name.startswith("results/"):
                snapshot.check(snapshot.sha((dest / code / name).read_bytes()) == digest, name)
        for other in set(index["packages"]) - {code}:
            snapshot.check(not (dest / other).exists(), f"{code} 意外收录 {other} 的结果")
        snapshot.check((dest / "config.zip").is_file() == spec["task1"], code)
        for target in spec["deploy"]:
            snapshot.check((dest / "output" / target).is_file(), target)
        for path in dest.rglob("*.py"):
            content = path.read_bytes()
            snapshot.check(not snapshot.MARKER.search(content), f"{code} 仍有站点占位符 {path}")
            compile(content, path.name, "exec")

    for code, group in index.get("groups", {}).items():
        dest = parent / code
        run(snapshot.ROOT, "snapshot.py", "--experiment", code,
            "--settings", str(settings), "--export", str(dest))
        # 联合导出必须恰好等于成员单独导出的并集，共享文件只能有一种内容。
        expected = {}
        for member in group["members"]:
            folder = parent / member
            for p in folder.rglob("*"):
                if p.is_file():
                    name = p.relative_to(folder)
                    digest = snapshot.sha(p.read_bytes())
                    snapshot.check(expected.setdefault(name, digest) == digest, f"依赖冲突 {name}")
        actual = {p.relative_to(dest): snapshot.sha(p.read_bytes())
                  for p in dest.rglob("*") if p.is_file()}
        snapshot.check(actual == expected, f"{code} 组内联合导出不一致")
        print(f"{code} 导出与成员独立导出逐文件一致，共 {len(actual)} 份文件。")


def main():
    snapshot.check(__debug__, "请勿使用 -O 关闭断言")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "export"
        run(snapshot.ROOT, "snapshot.py", "--export", str(root))
        check_exports(root.parent)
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
