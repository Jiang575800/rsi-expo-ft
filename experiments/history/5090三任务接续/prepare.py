"""下载并校验这批任务的原版 LIBERO 资源和官方 π₀.₅ 起点。"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
LIBERO = ROOT / "libero"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, path, verify):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not verify(path):
            raise ValueError(f"已存在的资源校验失败：{path}")
        return
    partial = path.with_name(path.name + ".part")
    print(f"准备 {path.relative_to(ROOT)}", flush=True)
    subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "12",
        "--max-time", "1800", "--retry", "4", "--retry-all-errors", "--retry-delay", "6",
        "--speed-limit", "1024", "--speed-time", "60", "--continue-at", "-",
        "--output", str(partial), url,
    ], check=True)
    if not verify(partial):
        raise ValueError(f"下载的资源校验失败：{partial}")
    partial.rename(path)


def prepare_libero(specs):
    revision = specs[0]["environment_provenance"]["revision"]
    archive = ROOT / f"libero-{revision}.tar.gz"
    if not LIBERO.exists():
        fetch(f"https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/{revision}",
              archive, lambda path: path.stat().st_size > 0)
        target = ROOT / "libero.unpacking"
        target.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(target)], check=True)
        target.rename(LIBERO)
    source = LIBERO / "libero" / "libero"
    settings = {"benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
                "init_states": str(source / "init_files"), "assets": str(source / "assets"),
                "datasets": str(ROOT / "demos")}
    for spec in specs:
        task = spec["task"]
        env = spec["environment_provenance"]
        stem = Path(task["demo_path"]).name.removesuffix("_demo.hdf5")
        for key, folder, suffix in (("bddl", "bddl_files", ".bddl"), ("init", "init_files", ".pruned_init")):
            path = source / folder / "libero_90" / (stem + suffix)
            if sha256(path) != env[f"{key}_sha256"]:
                raise ValueError(f"原版场景资源摘要不符：{path.name}")
    config = ROOT / "libero-config" / "config.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(json.dumps(settings) + "\n")


def main():
    specs = [json.loads(path.read_text()) for path in sorted((ROOT / "configs").glob("*.json"))]
    if {spec["task"]["task_id"] for spec in specs} != {5, 63, 45}:
        raise ValueError("任务配置不完整")
    locked = json.loads((CODE / "configs/experiments/libero_v3/pi05-libero-assets.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(prepare_libero, specs)]
        for spec in specs:
            task = spec["task"]
            url = task["demo_url"].replace("https://huggingface.co/", "https://hf-mirror.com/", 1)
            pending.append(pool.submit(fetch, url, ROOT / "demos" / task["demo_path"],
                                       lambda path, digest=task["demo_sha256"]: sha256(path) == digest))
        for name, obj in locked["objects"].items():
            url = f"https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/{name}"
            url += f"?generation={obj['generation']}"
            pending.append(pool.submit(fetch, url, ROOT / "official" / name,
                                       lambda path, size=obj["bytes"]: path.stat().st_size == size))
        for result in pending:
            result.result()
    (ROOT / "assets.ready").touch(exist_ok=True)
    print("公共资源已就绪，第四版启动器将在 SFT 前复核官方参数 CRC32C。", flush=True)


if __name__ == "__main__":
    main()
