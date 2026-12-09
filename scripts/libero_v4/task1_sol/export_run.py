"""导出任务 1 的两个独立代码版本，验证与实际运行版本的一致性。"""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = "a6cab04d54bdf7dc7f05ef99951ac557d48663c2"
SOL_HASHES = {
    "libero_driver.py": "75f6c0deb6b6b6ae7659fc1ba22463ee9bf13e923c051807b4c5cd9a73ada1e1",
    "subtasks/teacher.py": "407bb881f250a34d1adc14b02a8dde7fe1b7308c05919e3f3bf3641b56c4f98a",
    "subtasks/sol_route.py": "5cbffa8fcf0212a88d3be0e76aee50f19ac6e0385d077abde9a10424a5e63ca9",
    "subtasks/joint_budget.py": "a23124db139de1d7a2b0f9e8dceb36558d3dddd97961591ae31f07981243a8e3",
    "subtasks/supplement.py": "6abf8ee4d1be5a6bdecd46210a1324f58f414583fc0ddeeee20e1e0503888694",
}
LAUNCHERS = (
    "base.sh",
    "env.sh",
    "prepare.py",
    "menus.py",
    "baseline.py",
    "activate.py",
    "start.py",
    "queue_task1.py",
    "report.py",
    "check_route.py",
    "check_real.py",
    "replay_inputs.py",
)


def export(root):
    # 只从 Git 树生成训练代码，避免把本机凭据、模型或工作区的其他改动带进实验。
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    base, sol = root / "code", root / "sol-code"
    base.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "baseline.tar"
        subprocess.run(["git", "archive", "-o", str(archive), BASELINE], cwd=HERE.parents[2], check=True)
        subprocess.run(["tar", "-xf", str(archive)], cwd=base, check=True)
    shutil.copytree(base, sol)
    subprocess.run(
        ["git", "apply", "--no-index", "--unidiff-zero", str(HERE / "teacher.patch")], cwd=sol, check=True
    )
    sub = sol / "expo_ft/subtasks"
    for name in ("joint_budget.py", "sol_route.py"):
        shutil.copyfile(HERE / name, sub / name)
    # 复用同一账本实现。补充账本有独立的额度、授权标识和文件，不修改原账本。
    budget = (sub / "budget.py").read_text()
    supplement = budget.replace("V4_LIMIT_MICROUSD = 20_000_000", "V4_LIMIT_MICROUSD = 15_000_000")
    supplement = supplement.replace(
        "user-20261207-v4-shared-total-20-usd", "user-20261209-task1-35-usd-supplement-15-usd"
    )
    (sub / "supplement.py").write_text(supplement)
    for name, expected in SOL_HASHES.items():
        if hashlib.sha256((sol / "expo_ft" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"与任务 1 已运行的代码不符：{name}")
    for name in LAUNCHERS:
        shutil.copyfile(HERE / name, root / name)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="一个尚不存在的独立输出目录")
    export(parser.parse_args().output)
