"""核对公开源码，按需在新的目录中生成部署文件。只用标准库，不启动训练。"""
import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DIGEST = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
MARKER = re.compile(rb"__RSI_([A-Z0-9_]+)__")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(index, key):
    item = index["packages"][key]
    path = ROOT / item["path"] / "configs" / "experiment.json"
    data = path.read_bytes()
    check(sha(data) == item["sha256"], f"{key} 配置清单有变化")
    spec = json.loads(data)
    check(spec["id"] == key and spec["tag"] == item["tag"], f"{key} 版本不符")
    check(spec["baseline"] == index["baseline"], f"{key} 基座不符")
    for name, expected in spec["reports"].items():
        data = (ROOT / item["path"] / name).read_bytes()
        check(sha(data) == expected, f"{key} 文档或结果有变化 {name}")
    return spec


def release_units(index):
    """实验可单独导出。属于同一组的实验共用一个发布标签。"""
    units = {}
    owners = set()
    packages = index["packages"]
    for code, group in index.get("groups", {}).items():
        keys = group["members"]
        check(code not in packages and len(keys) >= 2, f"{code} 分组无效")
        for key in keys:
            check(key in packages and key not in owners, f"{key} 重复分组或不存在")
            check(packages[key]["tag"] == group["tag"], f"{key} 组标签不一致")
            owners.add(key)
        units[code] = keys
    units.update({key: [key] for key in packages if key not in owners})
    tags = [packages[keys[0]]["tag"] for keys in units.values()]
    check(len(set(tags)) == len(tags), "不同发布版本使用了相同标签")
    return units


def select(index, key):
    group = index.get("groups", {}).get(key)
    members = release_units(index)[key] if group else [key]
    sources, deploy = set(), set()
    include_task1 = False
    for member in members:
        spec = manifest(index, member)
        local = set(spec["sources"])
        needed = [index["task5"][p] for p in spec["deploy"]] + spec["entrypoints"]
        if spec["task1"]:
            check(index["task1"], f"{member} 缺少任务 1 配置")
            needed.extend(row[1] for row in index["task1"])
            include_task1 = True
        for name in needed:
            check(name in local, f"{member} 缺少依赖 {name}")
        sources.update(local)
        deploy.update(spec["deploy"])
    files = {name: index["files"][name] for name in sorted(sources)}
    paths = {k: index["storage"][k] for k in files if not k.startswith("../")}
    task5 = {k: index["task5"][k] for k in sorted(deploy)}
    task1 = index["task1"] if include_task1 else []
    check(len(set(paths.values())) == len(paths), f"{key} 源文件路径冲突")
    result = dict(baseline=index["baseline"], files=files, storage=paths, task5=task5,
                  packages={m: index["packages"][m] for m in members}, task1=task1,
                  config_zip_sha256=index["config_zip_sha256"] if task1 else None)
    if group:
        check(sha((ROOT / group["readme"]).read_bytes()) == group["sha256"],
              f"{key} 实验综述有变化")
        result["groups"] = {key: group}
    return result


def validate(index, key=None):
    if key:
        return select(index, key)
    for code in release_units(index):
        select(index, code)
    return index


def load_sources(index):
    files = {}
    for name, expected in index["files"].items():
        path = (ROOT / index["storage"].get(name, name)).resolve()
        check(path.is_relative_to(REPO) and path.is_file(), f"无效源文件 {name}")
        data = path.read_bytes()
        check(sha(data) == expected, f"文件与快照不一致 {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
        elif name.endswith(".json"):
            json.loads(data)
        files[name] = data
    return files


def render(files, replacements):
    """先替换站点标识，再依赖原文件摘要逐层更新引用。历史模型和数据摘要保持不变。"""
    revised = {name: replacements(name, data) for name, data in files.items()}
    for _ in range(32):
        changes = {}
        for name, old in files.items():
            new = revised[name]
            if old == new:
                continue
            before, after = sha(old).encode(), sha(new).encode()
            check(changes.setdefault(before, after) == after, f"同源文件修改不一致 {name}")
        # 始终从替换标识后的原文算起，避免误改本轮刚生成的摘要。
        updated = {
            name: DIGEST.sub(lambda m: changes.get(m[0], m[0]), replacements(name, data))
            for name, data in files.items()
        }
        if updated == revised:
            return revised
        revised = updated
    raise ValueError("摘要引用未收敛，请检查循环依赖")


def pack_task1(rows, files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, source, date, attrs in rows:
            entry = zipfile.ZipInfo(name, tuple(date))
            entry.external_attr = attrs
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, files[source])
    return stream.getvalue()


def check_bundles(files):
    for name, data in files.items():
        if not name.endswith(("/manifest.json", "/versions.json")):
            continue
        directory = Path(name).parent
        for target, expected in json.loads(data).items():
            if name.endswith("/teacher/manifest.json") and "/回执/" in target:
                continue  # 仅保留外部教师输入的摘要
            if directory.name == "回执" and target.endswith(".py"):
                path = directory.parent / target
            else:
                path = directory / target
            check(sha(files[str(path)]) == expected, f"清单与文件不符 {path}")


def configure(files, settings):
    values = json.loads(settings.read_text(encoding="utf-8"))
    markers = {k.decode() for b in files.values() for k in MARKER.findall(b)}
    template = set(json.loads((ROOT / "site.example.json").read_bytes()))
    check(isinstance(values, dict) and set(values) in (markers, template)
          and markers <= set(values), "配置项与站点模板不符")
    for key in markers:
        value = values[key]
        check(isinstance(value, str) and re.fullmatch(r"[\w.:-]+", value)
              and not MARKER.search(value.encode()), f"无效的站点标识 {key}")
        if key.startswith("JOB_"):
            check(re.fullmatch(r"[1-9][0-9]*", value), f"作业编号必须是数字 {key}")
    def replace(name, data):
        if name.endswith("/qreportpair.py"):
            # 这里的作业号原为 Python 整数字面量。其余作业号均在字符串中。
            data = data.replace(b"int('__RSI_JOB_PRIMARY__')", b"__RSI_JOB_PRIMARY__")
        return MARKER.sub(lambda m: values[m[1].decode()].encode(), data)

    return render(files, replace)


def export(dest, index, files, config):
    dest = dest.resolve()
    check(not dest.is_relative_to(REPO), "导出目录须在仓库外")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)

    def save(name, data):
        path = (dest / name).resolve()
        check(path.is_relative_to(dest), f"无效导出路径 {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)

    for key, item in index["packages"].items():
        spec = manifest(index, key)
        folder = ROOT / item["path"]
        if spec.get("portable"):
            # 可离线复算的实验也可能复用历史训练脚本。后者由下方的部署清单还原。
            deployed = {index["task5"][path] for path in spec["deploy"]}
            for name in spec["sources"]:
                if name in deployed:
                    continue
                check(name.startswith(key + "/"), f"独立导出路径错误 {name}")
                save(name, files[name])
            save(key + "/configs/experiment.json", (folder / "configs/experiment.json").read_bytes())
        for name in spec["reports"]:
            if spec.get("portable") or name.startswith("results/"):
                save(key + "/" + name, (folder / name).read_bytes())
    if config is not None:
        save("config.zip", config)
    for name, source in index["task5"].items():
        save("output/" + name, files[source])
    for name, data in files.items():
        if name.startswith(("history/", "six_gpu/")):
            save(name, data)
        elif name.startswith("runtime/rsi-task5-offline-bc-1214/"):
            save("output/" + name.removeprefix("runtime/"), data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=str.upper, help="只检查或导出指定实验，如 B1")
    parser.add_argument("--export", type=Path, help="在仓库外新建目录，生成部署包和源码")
    parser.add_argument("--settings", type=Path, help="私有站点标识配置，仅在导出时读取")
    args = parser.parse_args()
    if args.settings and not args.export:
        parser.error("--settings 需与 --export 一起使用")
    index = json.loads((ROOT / "snapshot.json").read_bytes())
    choices = [*index["packages"], *index.get("groups", {})]
    if args.experiment and args.experiment not in choices:
        parser.error("可选实验或实验组 " + ", ".join(choices))
    index = validate(index, args.experiment)
    files = load_sources(index)
    check_bundles(files)
    config = None
    if index["task1"]:
        config = pack_task1(index["task1"], files)
        check(sha(config) == index["config_zip_sha256"], "任务 1 配置包摘要不同，请核对 Python 与 zlib 版本")
    print(f"已核对 {len(files)} 份源码和配置，任务 1 部署包 {len(index['task1'])} 项，"
          f"任务 5 路径映射 {len(index['task5'])} 项。")
    if args.export:
        if args.settings:
            files = configure(files, args.settings)
            check_bundles(files)
            if config is not None:
                check(pack_task1(index["task1"], files) == config, "基础配置包不应包含站点参数")
        export(args.export, index, files, config)
        print("已导出本地文件。未连接云端，未执行实验。")


if __name__ == "__main__":
    main()
