"""核验主分支旧编号、V4 与八个独立实验。无需历史实验标签。"""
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
    old = {record["number"]: record for record in legacy["experiments"]}
    require(len(old) == len(legacy["experiments"]), "旧号重复")
    archive = (HERE / "README.md").read_text()
    source = legacy["source"]
    git("merge-base", "--is-ancestor", source, "HEAD")
    original = json.loads(git("show", f"{source}:experiments/snapshot.json"))
    require(original["baseline"] == base, "原始合集基座不符")
    for number, record in old.items():
        page = record["document"]
        require((HERE / page).is_file() and f"]({page})" in archive, f"旧 {number} 缺说明")
        require(set(record["reuses"]) <= old.keys(), f"旧 {number} 引用了未知编号")
        for entry in record["entrypoints"]:
            name = entry.removeprefix("experiments/")
            require(name in original["files"], f"旧 {number} 缺原始入口 {name}")
            path = HERE.parent / catalog["storage"][name]
            require(snapshot.sha(path.read_bytes()) == catalog["files"][name], f"入口有变化 {name}")
            if number in (24, 30):
                folder = "archive/" if number == 24 else "tools/"
                require(catalog["storage"][name].startswith(folder) and record["version"] is None,
                        f"旧 {number} 归档位置错误")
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
            require(old[number]["version"] == key, f"旧号 {number} 所属版本有误")
            seen.add(number)
            require(all(p.removeprefix("experiments/") in expected["files"]
                        for p in old[number]["entrypoints"]), f"{tag} 缺旧入口 {number}")
        # 当前说明可以修订链接。冻结版要按自身的文档摘要校验，其余内容逐项对照。
        prefix = "experiments/" + item["path"] + "/"
        packed = git("show", f"{commit}:{prefix}configs/experiment.json")
        frozen = json.loads(packed)
        spec["reports"]["README.md"] = frozen["reports"]["README.md"]
        require(spec == frozen, f"{tag} 发布配置或结果清单有变化")
        published = json.loads(git("show", f"{commit}:experiments/snapshot.json"))
        expected["packages"][key] = dict(item, sha256=snapshot.sha(packed))
        require(published == expected, f"{tag} 文件或部署清单不对应")
        current = tree(commit)
        wanted = dict(expected["storage"])
        files = {k: wanted.get(k, k) for k in expected["files"]}
        hashes = {(n[3:] if n.startswith("../") else "experiments/" + n): expected["files"][k]
                  for k, n in files.items()}
        hashes[prefix + "configs/experiment.json"] = snapshot.sha(packed)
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
    print(f"核验通过，V4、{len(old)} 份历史记录和 {len(versions)} 个独立版本。")


if __name__ == "__main__":
    main()
