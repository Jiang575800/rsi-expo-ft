from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

ROOT = Path.cwd()
ASSETS = ROOT / "assets"
STEM = "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"
HF_REV = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
HF = "https://huggingface.co"
LIBERO_REV = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
OPENPI_REV = "46407a41183b037313a383ff679683f2773b766d"

def download(url, path, *, size=None, checksum=None):
    path.parent.mkdir(parents=True, exist_ok=True)

    def valid(p):
        if not p.is_file() or (size is not None and p.stat().st_size != size):
            return False
        if checksum is not None:
            with p.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == checksum
        return p.stat().st_size > 0

    if valid(path):
        return path
    if path.exists():
        raise ValueError(f"已下载文件校验失败 {path.name}")
    partial = path.with_name(path.name + ".part")
    for attempt in range(5):
        try:
            if not valid(partial):
                count = partial.stat().st_size if partial.exists() and size is not None else 0
                headers = {"Range": f"bytes={count}-"} if 0 < count < size else {}
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    if headers and response.status == 206:
                        prefix = f"bytes {count}-"
                        if not response.headers.get("Content-Range", "").startswith(prefix):
                            raise ValueError("续传回执区间与请求不符")
                        mode = "ab"
                    else:
                        mode = "wb"
                    print("开始", path.name, "HTTP", response.status, flush=True)
                    with partial.open(mode) as dest:
                        shutil.copyfileobj(response, dest, length=2**20)
            if not valid(partial):
                raise ValueError(f"下载校验失败，收到 {partial.stat().st_size} 字节，预期 {size}")
            partial.rename(path)
            print("就绪", path.name, path.stat().st_size, flush=True)
            return path
        except Exception as error:
            print("重试", path.name, attempt + 1, type(error).__name__, str(error).split("?")[0], flush=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)

def github(repo, revision, dest):
    if dest.is_dir():
        return
    src = download(f"https://codeload.github.com/{repo}/tar.gz/{revision}", ASSETS / (dest.name + ".tar.gz"))
    staging = dest.with_name(dest.name + ".unpacking")
    staging.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(src), "--strip-components=1", "-C", str(staging)], check=True)
    staging.rename(dest)

def demo():
    path = f"libero_90/{STEM}_demo.hdf5"
    api = f"{HF}/api/datasets/yifengzhu-hf/LIBERO-datasets/tree/{HF_REV}/libero_90"
    with urllib.request.urlopen(api, timeout=40) as response:
        files = json.load(response)
    entry, = (entry for entry in files if entry["path"] == path)
    sha = entry["lfs"]["oid"]
    cls = type("DisableRedirect", (urllib.request.HTTPRedirectHandler,), {"redirect_request": lambda *args: None})
    url = f"{HF}/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{HF_REV}/{path}?download=true"
    path = download(url, ASSETS / Path(path).name, size=entry["size"], checksum=sha)
    (ASSETS / "demo.json").write_text(json.dumps(dict(path=str(path), url=url, sha256=sha, size=entry["size"]), indent=2))

def main():
    lock = json.loads((ROOT / "pi05-lock.json").read_text())
    with ThreadPoolExecutor(max_workers=8) as executor:
        runs = [
            executor.submit(demo),
            executor.submit(github, "Lifelong-Robot-Learning/LIBERO", LIBERO_REV, ASSETS / "libero"),
            executor.submit(github, "Physical-Intelligence/openpi", OPENPI_REV, ASSETS / "openpi"),
            executor.submit(github, "huggingface/lerobot", "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5", ASSETS / "lerobot"),
            executor.submit(download, "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
                            ASSETS / "openpi-cache/big_vision/paligemma_tokenizer.model",
                            checksum="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"),
            executor.submit(download,
                            "https://download.nvidia.com/XFree86/Linux-x86_64/580.105.08/NVIDIA-Linux-x86_64-580.105.08.run",
                            ROOT / "runtime/nvidia-580.105.08.run", size=396635119),
        ]
        for key, value in sorted(lock["objects"].items(), key=lambda item: -item[1]["bytes"]):
            url = f"https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/{key}?generation={value['generation']}"
            runs.append(executor.submit(download, url, ASSETS / "official" / key, size=value["bytes"]))
        for running in runs:
            running.result()
    (ASSETS / "downloaded").touch()

if __name__ == "__main__":
    main()