# 实验代码、离线校验与导出

[查看三条路线](https://github.com/Jiang575800/rsi-expo-ft#readme)　[按旧编号查代码](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/README.md)　[公共基座](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)

使用 Python 3.12。在仓库根目录运行下列命令，完整仓库和单实验源码包都适用。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../rsi-export
```

第一条检查本版文档、结果摘要、代码、模型配置和依赖清单。含任务 1 时还重建配置 ZIP，压缩库版本差异可能影响 ZIP 字节校验。第二条在仓库外创建一个不存在的目录并导出文件。需要从合集只取一项时，给任一命令追加 `--experiment B1` 等编号。导出与校验均不训练、不占用 GPU、不请求教师。

## C0 五任务复现

在仓库根目录执行 `python3 -B experiments/snapshot.py --experiment C0 --export ../C0-export`，即可进入 `../C0-export/C0` 查看说明、运行 `python3 -B analysis/verify.py`。五任务训练和评估配置、曲线及论文读数见 [C0 版本](https://github.com/Jiang575800/rsi-expo-ft/tree/C0-v1.0#readme)。原始上游代码、模型、仿真环境及 GPU 仅在重新训练时需要。

## C1 与 C2 分开导出

[C1 VLA 微调](https://github.com/Jiang575800/rsi-expo-ft/tree/C1-v2.0#readme) 包含 C1.1 回放、C1.2 复演、C1.3 重标注、C1.4 筛选与加权。可单独指定任一子编号。[C2 在线 Q 与 Critic 优化](https://github.com/Jiang575800/rsi-expo-ft/tree/C2-v2.0#readme) 单独提供四项诊断、干预记录和检查点复算。按下载的版本运行对应的两行。C0 和 C5 各自独立。

~~~sh
python3 -B experiments/snapshot.py --experiment C1 --export ../C1-export
python3 -B ../C1-export/C1.4/analysis/verify.py
python3 -B experiments/snapshot.py --experiment C2 --export ../C2-export
python3 -B ../C2-export/C2/analysis/verify.py
~~~

## 源码如何对应运行目录

1. 进入所选实验的 README，看实际对照、测法和入口文件。各自的 `configs/experiment.json` 记录旧编号、版本、外部依赖所需源码、入口和结果摘要。
2. [snapshot.json](snapshot.json) 的 `storage` 把旧运行路径映射到现在的源码文件。部署依赖可以来自其他实验。按清单导出后，`history/` 放早期脚本，`six_gpu/` 放联调和多卡部署版本，`output/` 按历史路径重建任务 5 的驱动和配置。任务 1 的基础配置在 `config.zip`，汇总结果位于各编号的 `results/`。只导出本版需要的内容。
3. 检查模型、资产和回放是否齐全。历史构建程序会改写目录，须在导出副本中使用。训练脚本沿用原有绝对部署路径、时间窗和互斥逻辑，实际执行前要按目标环境准备路径、排期、权重、示范和断点。仓库内的相对位置用于读代码，导出副本才还原相邻脚本和模块。

## 站点配置与公开范围

仓库通过 `__RSI_…__` 占位符隐藏站点、作业、数据集和显卡标识。如需映射自己的环境，在仓库外按 [site.example.json](site.example.json) 的字段填写非敏感标识，再运行下列命令。作业编号使用数字字符串。若模板没有字段则不需要站点替换。

```sh
python3 -B experiments/snapshot.py --settings ../site.local.json --export ../rsi-configured
```

配置文件不能填写密钥。旧教师客户端从环境变量 `RSI_TEACHER_API_KEY` 读取密钥。模型、原始轨迹、完整回执、教师输入和个人环境均不随版本发布。离线检查只证明文件与配置一致。缺少外部数据时不能重跑训练或从头复算全部结果。

## 在主分支检查合集

第一条需 NumPy、Pillow，会在临时目录重建训练入口并运行离线测试。第二条需要完整的主分支历史、`v4-base` 和八个研究版本标签。独立源码包使用本页开头的校验命令。

```sh
python3 -B experiments/check_offline.py
python3 -B experiments/versions/check.py
```

[B1](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0) 是固定动作的语言重标注实验。B2 仅说明系统流程已联通。C4 仅归档，旧 30 归调度工具。标签和维护方法详见[版本维护说明](https://github.com/Jiang575800/rsi-expo-ft/blob/main/docs/版本维护.md)。
