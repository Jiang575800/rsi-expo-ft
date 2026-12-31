"""从干净的当前提交打包单项实验或实验组。只创建本地提交对象，标签与发布由维护者单独完成。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import snapshot


def git(*args, data=None, env=None):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent, input=data, env=env)


def package(code):
    snapshot.check(not git("status", "--porcelain", "--untracked-files=no"), "请先提交已跟踪的改动")
    catalog = json.loads((ROOT / "snapshot.json").read_bytes())
    units = snapshot.release_units(catalog)
    snapshot.check(code in units, "请使用发布编号 " + ", ".join(units))
    selected = snapshot.select(catalog, code)
    group = selected.get("groups", {}).get(code)
    item = group or selected["packages"][code]
    specs = {k: snapshot.manifest(selected, k) for k in units[code]}
    if not group:
        folder = item["path"]
        spec = specs[code]
    contents = snapshot.load_sources(selected)
    snapshot.check_bundles(contents)
    if selected["task1"]:
        packed = snapshot.pack_task1(selected["task1"], contents)
        snapshot.check(snapshot.sha(packed) == selected["config_zip_sha256"], "配置包不一致")
    baseline = selected["baseline"]
    snapshot.check(git("rev-parse", "v4-base^{commit}").decode().strip() == baseline, "基座偏移")
    snapshot.check(not git("tag", "--list", item["tag"]), "标签已存在，先升级本实验版本号")
    entries = {}
    for row in git("ls-tree", "-rz", "HEAD").split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            entries[path.decode()] = meta.split()[2]
    names = set(selected["storage"].values())
    names.update({"snapshot.py", ".gitignore", ".gitattributes", "conftest.py", "README.md"})
    for key, record in selected["packages"].items():
        prefix = record["path"] + "/"
        names.add(prefix + "configs/experiment.json")
        names.update(prefix + name for name in specs[key]["reports"])
    if group:
        names.add(group["readme"])
    for logical in selected["files"]:
        if logical.startswith("../"):
            path = logical[3:]
            snapshot.check(git("rev-parse", baseline + ":" + path).strip() == entries[path],
                           f"基座文件变化 {path}，需显式处理依赖")
    marker = sorted({key.decode() for b in contents.values() for key in snapshot.MARKER.findall(b)})
    site = {k: "__RSI_" + k + "__" for k in marker}
    if group or spec.get("portable"):
        overview = Path(group["readme"]) if group else Path(folder) / "README.md"
        prefix = "experiments/" + overview.parent.as_posix() + "/"
        header = (ROOT / overview).read_text(encoding="utf-8").replace("](./", "](" + prefix)
        header += "\n[上游项目说明](docs/EXPO-FT.md)　[导出说明](experiments/README.md)\n"
    else:
        header = (f"# {code} {spec['title']}\n\n**{spec['role']}**　{spec['finding']}\n\n"
                  f"[实验设计、对照和结果](experiments/{folder}/README.md)　"
                  f"[汇总数据](experiments/{folder}/results/)　[环境与部署](experiments/README.md)\n\n"
                  f"固定版本 \x60{item['tag']}\x60，基于 \x60v4-base\x60（\x60{baseline[:7]}\x60）。"
                  "只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。\n\n"
                  "\x60\x60\x60sh\npython3 -B experiments/snapshot.py\n"
                  f"python3 -B experiments/snapshot.py --export ../{item['tag']}-export\n\x60\x60\x60\n\n"
                  "[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　"
                  "[上游项目说明](docs/EXPO-FT.md)\n")
    table = {"experiments/" + p: entries["experiments/" + p] for p in names}
    table["docs/EXPO-FT.md"] = entries["docs/EXPO-FT.md"]
    def blob(data):
        return git("hash-object", "-w", "--stdin", data=data).strip()
    for name, obj in [("experiments/snapshot.json", selected), ("experiments/site.example.json", site)]:
        table[name] = blob((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())
    table["README.md"] = blob(header.encode())
    # 仅在独立索引写入白名单。不会检出其他分支或把用户的本地文件加入源码包。
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("read-tree", baseline, env=env)
        rows = b"".join(b"100644 " + oid + b"\t" + p.encode() + b"\0" for p, oid in table.items())
        git("update-index", "-z", "--index-info", data=rows, env=env)
        tree = git("write-tree", env=env).decode().strip()
        if group:
            message = f"{item['tag']} {item['title']} " + "、".join(units[code])
        else:
            message = f"{item['tag']} {spec['title']}\n\n{spec['role']}。{spec['finding']}"
        print(git("commit-tree", tree, "-p", baseline, "-m", message).decode().strip())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("id", help="发布编号，例如 B1 或 C123")
    package(cli.parse_args().id)
