# C0 五任务运行入口

在本目录运行 `python3 -B run.py plan` 可离线查看五项任务和原定预算。它不会加载模型或启动训练。[实验配置](experiment.json) 中的 `stops` 是计划上限，已完成进度见实验结果表。

## 准备环境

使用 Linux x86_64、Python 3.12.7、CUDA 12 及支持 EGL 的 NVIDIA 驱动。在独立虚拟环境中运行 `python3 -m pip install --no-deps -r requirements.txt`。依赖表按运行时实际生效的版本整理，保留无界面的 OpenCV。JAX 0.5.3、Flax 0.10.6、Optax 0.1.5、Orbax Checkpoint 0.5.23、Chex 0.1.86、TensorFlow Probability 0.19.0 均由预检核实。不同版本的驱动和系统库仍可能影响渲染或数值。

设置 `C0_ROOT` 指向仓库外的资产目录。以下 Git 仓库按[源码锁定表](sources.json)检出对应提交。资产、权重和上游训练代码均需另备，运行入口不会自动部署云端作业。

| C0_ROOT 下的相对路径 | 来源与用途 |
| --- | --- |
| `faster_vla/` | [FASTER 作者训练仓库](https://github.com/alexanderswerdlow/faster_vla/tree/9cff3db0a8c687377c6b80045d2e0820dcfc547a)，使用 `scripts/libero/run_plain_expo_libero.sh` 的参数 |
| `faster_vla/openpi/` | [作者 OpenPI 子模块](https://github.com/alexanderswerdlow/faster_openpi/tree/a6d9cee754a715f2847e2bde4f2ae44dd2964f22)，在父仓库执行 `git submodule update --init openpi` |
| `LIBERO/` | [LIBERO 原版任务与初态](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)，须保留 Git 元数据 |
| `lerobot/` | [LeRobot](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5)，须保留 Git 元数据 |
| `pi05_libero/` | `gs://openpi-assets/checkpoints/pi05_libero`，包含 `params/` 和 `assets/`。按[模型对象清单](pi05-lock.json)核对版本、字节数和 CRC32C |
| `openpi-cache/big_vision/paligemma_tokenizer.model` | [PaliGemma 分词器](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model) |

## 核对与运行

```bash
export C0_ROOT="$HOME/c0-assets"
export C0_OUTPUT="$HOME/c0-results"
python3 -B run.py verify-source
python3 -B run.py check
```

第一条 Python 命令只需标准库和带子模块的训练源码，检查 116 份文件、五组启动参数及轮换补丁。第二条使用 CPU 核对 LIBERO、模型、归一化、任务、环境版本、LoRA 张量及回放采样，需要完整资产和依赖。

复现原来的双卡安排时，分别在两个终端运行以下两行。两个终端都要设置相同的环境变量并使用同一个虚拟环境。每条命令使用一张物理卡，任务间不共享经验回放和模型状态。只跑一项时，例如 `python3 -B run.py train --gpu 0 --tasks 29`。请选择新的输出目录，避免覆盖历史记录。

```bash
python3 -B run.py train --gpu 0 --tasks 29 28
python3 -B run.py train --gpu 1 --tasks 60 79 2
```

[训练循环](rounds_egl.py)在内存中对锁定的作者入口加入日志、回放文件映射和轮换点，保留原始更新函数。每卡依次完成各任务的初测、第 1 局和其后每满 5 局的轮换。[兼容入口](egl_bridge.py)适配 robosuite 1.4.1 与 PyOpenGL 3.1.7 的 EGLConfig 句柄。

训练日志、测试逐局成败和动态权重保存到 `$C0_OUTPUT/runs/t编号/`。回放文件映射与快照占用大量磁盘。若在输出根目录创建 `PAUSE` 文件，各进程会在下一次回合结算时保存当前任务并退出。其余等待中的任务不会额外保存。快照没有完整回放和仿真现场，不能直接逐步续训。
