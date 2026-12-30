"""在含标签的 Git 仓库校验实验版本。只读取 Git 对象，不切换分支。"""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def resolve(tag):
    return git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").decode().strip()


def main():
    index = json.loads((HERE / "index.json").read_bytes())
    base = index["baseline"]
    require(resolve("v4-base") == base, "V4 基座标签不符")
    seen = {base}
    numbers = set()
    labels = {e["tag"] for e in index["experiments"]}
    routes = {k: (HERE / (k + ".md")).read_text(encoding="utf-8")
              for k in ("guidance", "relabel", "base")}
    routes["support"] = (HERE / "README.md").read_text(encoding="utf-8")
    for entry in index["experiments"]:
        tag = entry["tag"]
        number = entry["number"]
        route = entry["route"]
        require(number not in numbers, f"{tag} 原编号重复")
        numbers.add(number)
        require(set(entry["reuses"]) <= labels, f"{tag} 缺少依赖版本")
        note = tag.rsplit("-v", 1)[0] + ".md"
        require((HERE / note).is_file() and f"]({note})" in routes[route], f"{tag} 缺少路线入口")
        commit = resolve(tag)
        require(commit == entry["commit"] and commit not in seen, f"{tag} 提交不符或重复")
        seen.add(commit)
        parent = git("show", "-s", "--format=%P", commit).decode().strip()
        require(parent == entry["parent"], f"{tag} 上一版本不符")
        manifest = git("show", f"{commit}:experiments/snapshot.json")
        digest = hashlib.sha256(manifest).hexdigest()
        require(digest == entry["manifest_sha256"], f"{tag} 校验清单有变")
        spec = json.loads(manifest)
        require(spec["baseline"] == base, f"{tag} 公共基座不符")
        names = set(git("ls-tree", "-rz", "--full-tree", "--name-only", commit).decode().split("\0"))
        expected = {"experiments/" + n for n in spec["files"] if not n.startswith("../")}
        managed = ("experiments/history/", "experiments/runtime/", "experiments/six_gpu/")
        require({n for n in names if n.startswith(managed)} == expected, f"{tag} 源码范围不符")
        require(set(entry["entrypoints"]) <= expected, f"{tag} 入口缺失")
        require(tag in git("show", f"{commit}:README.md").decode(), f"{tag} 说明缺失")
    print(f"已核对 V4 基座与 {len(seen)-1} 个版本的路线、标签、提交、清单和入口。")


if __name__ == "__main__":
    main()
