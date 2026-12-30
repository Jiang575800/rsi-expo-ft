"""三卡作业独立安装、校验公开资产，重建原混合 SFT 的 71 个张量。"""

import sys, os, hashlib, json, subprocess as sp, time, zipfile, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.umask(0o077)
root = Path("/trisol/output")
base = root / "rsi-task2-sol-1209"
rt = base / "runtime"
hold = root / "rsi-holdout-1212"
target = hold / "task1-transfer"
tmp = root / "transfer1229"
driver = root / "rsi-guide-single-1221/rl1229three"
code = root / "rsi-next-task5-prep-1210/mixed-sft-holdout-30/code"
py = rt / "env/bin/python"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def get(p):
    return json.loads(p.read_bytes())


def unpack():
    arc = tmp / "config.zip"
    assert (
        digest(arc)
        == "8d60d793cd96def0e21c50524ac4f0a919ef9c5fd16d5f41d569064853761278"
    )
    with zipfile.ZipFile(arc) as z:
        for n in z.namelist():
            assert n.startswith("rsi-") and ".." not in Path(n).parts
            p = root / n
            if p.exists():
                assert p.read_bytes() == z.read(n)
            else:
                z.extract(n, root)
    assert (
        digest(hold / "receipt.json")
        == "7a48496f0702427d834a5be080c6e0a02ea185575cee23ff94df888b4ddc57ed"
    )


def run(*args):
    sp.run(list(map(str, args)), check=True)


def install():
    os.environ.update(
        UV_PYTHON_INSTALL_DIR=str(rt / "cpython"),
        UV_HTTP_TIMEOUT="180",
        UV_CONCURRENT_DOWNLOADS="10",
        UV_LINK_MODE="copy",
    )
    uv = rt / "bootstrap/bin/uv"
    if not uv.exists():
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            rt / "bootstrap",
            "uv==0.13.13",
        )
    if not py.exists():
        run(uv, "venv", "--python", "3.12.7", rt / "env")
    run(
        uv,
        "pip",
        "install",
        "--python",
        py,
        "--no-deps",
        "-r",
        rt / "headless-requirements.txt",
    )
    if not (rt / "cv2-headless/cv2").exists():
        run(
            uv,
            "pip",
            "install",
            "--python",
            py,
            "--no-deps",
            "--target",
            rt / "cv2-headless",
            "opencv-python-headless==4.11.0.86",
        )
    run(
        py,
        "-c",
        "import sys,jax;print(sys.version,jax.devices());assert len(jax.devices())==3",
    )
    (rt / "ready").touch()


def assets():
    import assets as a

    if not hasattr(hashlib, "file_digest"):

        def file_digest(stream, name):
            h = hashlib.new(name)
            for part in iter(lambda: stream.read(2**20), b""):
                h.update(part)
            return h

        hashlib.file_digest = file_digest

    (task,) = get(hold / "task1.json")["tasks"]
    demo = Path(task["demo_path"])
    assert demo.parent == target
    stem = demo.name.removesuffix("_demo.hdf5")
    a.STEM = stem
    ver = sp.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    assert len(ver) == 3 and len(set(ver)) == 1
    v = ver[0]

    def egl():
        path = rt / ("nvidia-" + v + ".run")
        url = f"https://download.nvidia.com/XFree86/Linux-x86_64/{v}/NVIDIA-Linux-x86_64-{v}.run"
        if not (rt / "nvidia-user/10_nvidia.json").exists():
            a.download(url, path, size=396635119 if v == "580.105.08" else None)
            run("sh", path, "--extract-only", "--target", rt / "nvidia-user")
        lib = rt / "egl/lib"
        lib.mkdir(parents=True, exist_ok=True)
        links = {
            "libEGL.so.1": "libEGL.so.1.1.0",
            "libEGL_nvidia.so.0": "libEGL_nvidia.so." + v,
            "libGLESv2.so.2": "libGLESv2.so.2.1.0",
        }
        for x in [
            "libEGL_nvidia.so.",
            "libGLX_nvidia.so.",
            "libnvidia-eglcore.so.",
            "libnvidia-glcore.so.",
            "libnvidia-glsi.so.",
        ]:
            links[x + v] = x + v
        for x in ["libGLdispatch.so.0", "libOpenGL.so.0"]:
            links[x] = x
        for k, t in links.items():
            src = rt / "nvidia-user" / t
            assert src.exists(), src
            if not (lib / k).is_symlink():
                (lib / k).symlink_to(src)

    with ThreadPoolExecutor(10) as pool:
        todo = []

        def add(*ar, **kw):
            todo.append(pool.submit(*ar, **kw))

        add(egl)
        add(
            a.download,
            f"{a.HF}/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{a.HF_REV}/libero_90/{demo.name}?download=true",
            demo,
            size=1061837668,
            checksum=task["demo_sha256"],
        )
        for name, repo, rev in [
            ("libero", "Lifelong-Robot-Learning/LIBERO", a.LIBERO_REV),
            ("openpi", "Physical-Intelligence/openpi", a.OPENPI_REV),
            (
                "lerobot",
                "huggingface/lerobot",
                "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5",
            ),
        ]:
            add(a.github, repo, rev, a.ASSETS / name)
        add(
            a.download,
            "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
            a.ASSETS / "openpi-cache/big_vision/paligemma_tokenizer.model",
            checksum="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6",
        )
        for key, item in sorted(
            get(base / "pi05-lock.json")["objects"].items(),
            key=lambda kv: -kv[1]["bytes"],
        ):
            url = f"https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/{key}?generation={item['generation']}"
            add(a.download, url, a.ASSETS / "official" / key, size=item["bytes"])
        for f in todo:
            f.result()
    for n, e, h in [
        ("bddl_files", ".bddl", "bddl_sha256"),
        ("init_files", ".pruned_init", "init_sha256"),
    ]:
        assert (
            digest(a.ASSETS / "libero/libero/libero" / n / "libero_90" / (stem + e))
            == task[h]
        )
    (rt / "assets.ready").touch()


def assemble():
    p = target / "lora.npz"
    if not p.exists():
        with p.with_suffix(".pending").open("wb") as f:
            for i in range(48):
                f.write((tmp / ("lora-%03d" % i)).read_bytes())
        assert digest(p.with_suffix(".pending")) == get(hold / "receipt.json")["bundle"]
        p.with_suffix(".pending").rename(p)
    assert (
        digest(p) == "b18fbcc9f333fe12750849d5fa80342278079b2b56f0de1400c9d5ddc58dea4c"
    )
    print("混合 SFT LoRA 摘要已核验", flush=True)


def rebuild():
    assemble()
    os.environ.update(
        PYTHONPATH=":".join(
            map(
                str,
                [
                    rt / "cv2-headless",
                    code,
                    base / "assets/libero",
                    base / "assets/openpi/src",
                    base / "assets/openpi/packages/openpi-client/src",
                    base / "assets/lerobot",
                ],
            )
        ),
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYNPUT_BACKEND="dummy",
        LIBERO_CONFIG_PATH=str(rt / "libero-config"),
    )
    prev = get(target / "tensor-verification.json")
    src = (hold / "任务1准备.py").read_text()
    assert src.count("TRANSFER/'tensor-verification.json'") == 1
    script = hold / "rebuild.py"
    script.write_text(
        src.replace(
            "TRANSFER/'tensor-verification.json'", "TRANSFER/'new-verified.json'"
        )
    )
    if not (target / "new-verified.json").exists():
        run(py, "-B", "-u", script, "weights")
    new = get(target / "new-verified.json")
    assert (
        new["原始张量逐项一致"] == 71
        and prev["原始检查点SHA256"] == new["原始检查点SHA256"]
    )
    proof = dict(
        tensors=71,
        previous=prev["重建检查点SHA256"],
        actual=new["重建检查点SHA256"],
        receipt=digest(hold / "receipt.json"),
        lora=digest(target / "lora.npz"),
    )
    print(proof, flush=True)
    (driver / "reconstruction.json").write_text(json.dumps(proof))


if __name__ == "__main__":
    unpack()
    os.chdir(base)
    sys.path.insert(0, str(base))
    for task in sys.argv[1:]:
        if task == "all":
            with ThreadPoolExecutor(2) as pool:
                for f in [pool.submit(install), pool.submit(assets)]:
                    f.result()
            for _ in range(600):
                if all((tmp / ("lora-%03d" % i)).is_file() for i in range(48)):
                    break
                time.sleep(2)
            rebuild()
        else:
            dict(assets=assets, install=install, rebuild=rebuild, assemble=assemble)[
                task
            ]()
