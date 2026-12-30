"""只读核验旧科学记录、基座，以及八个独立源码版本。需 Git 完整历史和远端标签。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import snapshot


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parent.parent)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def resolve(tag):
    return git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").decode().strip()


def tree(commit):
    values = {}
    for row in git("ls-tree", "-r", "-z", commit).split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            values[path.decode()] = meta.split()[2]
    return values


def main():
    legacy = json.loads((HERE / "index.json").read_bytes())
    catalog = json.loads((HERE.parent / "snapshot.json").read_bytes())
    versions = json.loads((HERE / "releases.json").read_bytes())
    base = resolve("v4-base")
    require(base == legacy["baseline"] == catalog["baseline"], "基座提交不同")
    labels = {v["tag"] for v in legacy["experiments"]}
    archive = (HERE / "README.md").read_text()
    old = {}
    for item in legacy["experiments"]:
        tag = item["tag"]
        commit = resolve(tag)
        number = item["number"]
        require(number not in old and tag in archive, f"{tag} 编号或旧入口异常")
        require(commit == item["commit"] and set(item["reuses"]) <= labels, f"{tag} 提交或依赖不符")
        require(git("show", "-s", "--format=%P", commit).decode().strip() == item["parent"], tag)
        data = git("show", f"{commit}:experiments/snapshot.json")
        require(hashlib.sha256(data).hexdigest() == item["manifest_sha256"], tag)
        spec = json.loads(data)
        require(spec["baseline"] == base, f"{tag} 公共基座不符")
        files = tree(commit)
        expected = {"experiments/" + p for p in spec["files"] if not p.startswith("../")}
        managed = ("experiments/history/", "experiments/runtime/", "experiments/six_gpu/")
        require({p for p in files if p.startswith(managed)} == expected, f"{tag} 源码范围不符")
        require(set(item["entrypoints"]) <= expected, f"{tag} 缺少入口")
        require(tag in git("show", f"{commit}:README.md").decode(), f"{tag} 缺少说明")
        old[number] = item
    require(set(old) == set(range(1, 31)) - {10, 11}, "历史编号缺失")
    require(set(versions) == set(catalog["packages"]), "新版索引不完整")
    seen = set()
    release_commits = set()
    for key, item in catalog["packages"].items():
        spec = snapshot.manifest(catalog, key)
        expected = snapshot.select(catalog, key)
        tag = item["tag"]
        commit = resolve(tag)
        require(versions[key] == dict(tag=tag, commit=commit), f"{tag} 版本指针不符")
        require(commit not in release_commits, f"{tag} 不是独立版本")
        release_commits.add(commit)
        require(git("merge-base", "--is-ancestor", base, commit) == b"", tag)
        for number in spec["legacy"]:
            require(number in old and number not in seen, f"旧号 {number} 重复或未知")
            seen.add(number)
            require(all(p.removeprefix("experiments/") in expected["files"]
                        for p in old[number]["entrypoints"]), f"{tag} 缺旧入口 {number}")
        published = json.loads(git("show", f"{commit}:experiments/snapshot.json"))
        require(published == expected, f"{tag} 清单不对应")
        current = tree(commit)
        wanted = dict(expected["storage"])
        files = {k: wanted.get(k, k) for k in expected["files"]}
        hashes = {(n[3:] if n.startswith("../") else "experiments/" + n): expected["files"][k]
                  for k, n in files.items()}
        prefix = "experiments/" + item["path"] + "/"
        hashes[prefix + "configs/experiment.json"] = item["sha256"]
        hashes.update({prefix + p: sha for p, sha in spec["reports"].items()})
        allowed = {"experiments/" + p for p in ["snapshot.py", "snapshot.json", "README.md",
                   ".gitignore", ".gitattributes", "conftest.py", "site.example.json"]}
        actual = {p for p in current if p.startswith("experiments/")}
        require(actual == allowed | {p for p in hashes if p.startswith("experiments/")}, tag)
        # 一次读取全部对象，逐个检查内容，不把标签检出到工作区。
        data = git("archive", "--format=tar", commit, "--", *hashes)
        import io
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for path, digest in hashes.items():
                require(snapshot.sha(tar.extractfile(path).read()) == digest, f"{tag} 文件有变 {path}")
        require(tag in git("show", f"{commit}:README.md").decode(), tag)
        print(f"{tag}  {commit[:7]}  {len(files)} 份源码和配置")
    require(seen == set(old) - {24, 30}, "归档、工具或合并范围不符")
    print(f"核验通过，V4、{len(old)} 个历史版本和 {len(versions)} 个独立版本。")


if __name__ == "__main__":
    main()
