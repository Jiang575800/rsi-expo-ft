# RSI 的 LIBERO 实验代码

**[按三条研究路线查看实验设计、备注与源码下载](versions/README.md)** · [校验版本标签](versions/check.py)

本页列出合集的历史目录和部署依赖。单独复查某一实验时，请使用对应标签下的 README 和版本清单。

这里整理了 2026 年 12 月的任务 1 和任务 5 实验。基线为 V4 提交 `f868e44`。查某次实验时，先看下表中的实际入口，再看它调用的 [EXPO 学习器](../expo_ft/agents/alg/expo_ft.py) 和 [π0.5 策略](../expo_ft/agents/vla/pi05.py)。

## 任务 5 · 布丁入屉并关屉

| 要查的版本 | 从哪里开始 | 需要区分的地方 |
| --- | --- | --- |
| 12 月 30 日，三卡 C 组从 180 局续到 300 局 | [调度 run300.py](history/任务5三卡续训300局-20261230/run300.py) → [磁盘恢复 disk300.py](history/任务5三卡续训300局-20261230/disk300.py) → [训练逻辑 train300.py](history/任务5三卡续训300局-20261230/train300.py) | [prepare300.py](history/任务5三卡续训300局-20261230/prepare300.py) 校验原始 C 组第 31,224 步断点。原进程和重载后的完整状态摘要不同，单列 E180R 重载对照。保留早期入口 `queue300.py` 供比较。 |
| 12 月 29 日，三卡 C 组 180 局 | [训练 train180.py](six_gpu/expo/three/train180.py) · [队列](six_gpu/expo/three/queue180.py) · [验收](six_gpu/expo/three/accept180.py) | 300 局续训使用此版。冻结 VLA，预热 10 局，之后每个完整回合更新 3 次，全局批量 32，UTD 为 10。 |
| 12 月 29 日，旧双卡队列 | [旧版 train180.py](history/任务5在线RL180局-20261229/train180.py) | 180 局是计划预算。冻结组采集到第 85 局后停止，保留第 60 局评估。此版按有效步数结算。 |
| 独立留出评估 | [holdout.py](six_gpu/expo/holdout/holdout.py) | 按布局划分三卡，分别记录动作种子和环境种子。 |

三卡训练会读取 [qentry117.py](runtime/rsi-task5-q72-1217/qentry117.py) 和 [双卡配对驱动](runtime/rsi-task5-force-1218/cross67/pair/expo_ft/libero_driver.py)，动态生成训练循环。校验用的[基座驱动](runtime/rsi-next-task5-prep-1210/baseline-code/expo_ft/libero_driver.py)单独保留。更早的实验可从[基座泛化](history/EXPO基座泛化-20261226/)、[固定回放池](history/任务5固定池-20261216/)、[Q 筛选](history/任务5Q筛选-20261217/)、[FORCE](history/任务5FORCE-20261218/)、[动作重标与 Q 软蒸馏](history/任务5动作重标与Q软蒸馏-20261229/)和[离线 BC](runtime/rsi-task5-offline-bc-1214/)进入。

## 任务 1 · 关屉后把黑碗放到柜顶

| 实验 | 代码入口 | 负责的步骤 |
| --- | --- | --- |
| 六卡对照中的动态教师 | [run1.py](six_gpu/demo/bundle/run1.py) · [cycle.py](six_gpu/demo/bundle/cycle.py) · [optimize.py](six_gpu/demo/bundle/optimize.py) | 每 10 步选令，按整局收集回放，联合更新 64 次。训练种子 621 和 622 各有重标注开、关两组。 |
| 主令与子任务监督 | [dispatch.py](six_gpu/demo/bundle/dispatch.py) · [rules.py](six_gpu/demo/bundle/rules.py) | 判断何时请求教师，审核子目标窗口，控制采样。 |
| 成功轨迹 Q 重标 | [study.py](six_gpu/qstudy/bundle/study.py) · [engine.py](six_gpu/qstudy/bundle/engine.py) | 从同一训练后状态比较零权重、原动作、Q 选动作和均匀抽样。 |
| 同机初评与交叉诊断 | [621 初评](six_gpu/same621/bundle/proof.py) · [622 交叉评估](six_gpu/swap622/bundle/swap_proof.py) | 补齐同机初评，分别交换 VLA 和其余组件。 |
| 前期实验 | [事后重标注](history/任务1事后重标注-20261224/) · [三阶段 Agent](history/任务1三阶段Agent-20261228/) · [动态教师构建输入](history/任务1每10步动态引导-20261229/) | 保留六卡复测前的方案和构建输入。 |

[六卡调度](six_gpu/chain.py)负责分支交接，[配对复核](six_gpu/analysis.py)负责比较结果。`six_gpu/*/bundle/` 是各实验实际部署版本的公开副本。读代码优先从这里进入。对应的 `build.py` 说明它们怎样从早期版本生成。

## 在本机核对版本

在仓库根目录运行。建议使用 Python 3.12。第一条只用标准库，第二条还需要 NumPy 和 Pillow。两条命令都不会启动 GPU 作业或调用教师。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/check_offline.py
```

第一条检查 [版本清单](snapshot.json) 中的 548 份文件，包括从 V4 直接复用的 72 份文件。它还会重建任务 1 的 87 项配置包并核对 SHA-256。ZIP 字节摘要与压缩库实现有关。第二条在临时目录重建分支、检查三个训练阶段的代码依赖、模拟 300 局更新次数，并运行 39 项离线测试。依赖真实回执的历史测试不在此集合中。

## 导出与复用

在仓库外指定一个尚未创建的目录。以下命令只生成本地文件。

```sh
python3 -B experiments/snapshot.py --export ../rsi-export
```

- `config.zip` 是任务 1 的基础配置包。包含模型文件摘要和环境依赖，模型权重需另行准备。
- `output/` 按原先的 `/trisol/output/` 相对路径组织任务 5 依赖。[清单](snapshot.json) 中的 `task5` 将 107 个目标路径映射到仓库源文件。独立的离线 BC 脚本也会一并导出。
- `history/` 和 `six_gpu/` 保存本地实验脚本与部署版本。只在导出目录运行可能写入文件的分支构建程序。

公开版本使用 `__RSI_…__` 标记代替团队、作业、数据集引用和物理显卡标识。如需生成指定环境的副本，在仓库外按 [site.example.json](site.example.json) 填写站点信息，使用以下命令。作业编号填数字字符串，显卡标识按物理卡 0、1、2 顺序填写。导出工具会同步更新源码间的摘要引用。配置文件只放站点标识，切勿填入密钥。

```sh
python3 -B experiments/snapshot.py --settings ../site.local.json --export ../rsi-configured
```

**复现范围**　脚本保留原实验的时间窗、作业互斥、路径和断点校验。实验已过原排期，新训练需要另设排期、资源和输出目录。训练还依赖 LIBERO 资产、专家示范、混合 SFT 权重、回放、优化器和历史断点。教师端的旧输入和调用回执只保留[摘要](six_gpu/demo/teacher/manifest.json)。这些外部数据和个人配置均未随源码发布。历史脚本中的部分分析与检查仍需原始数据目录。使用教师 API 的旧客户端从环境变量 `RSI_TEACHER_API_KEY` 读取密钥。未单独配置的文档同步保持关闭。

## 后续版本

同一任务下保留不同训练协议的独立入口。需要复查某次运行时，先用对应的 Git 提交核对清单。新增实验时，请将脚本和小型配置放在独立目录，记录基座提交、使用的入口、训练预算及外部输入。将权重、回放和逐局日志留在运行目录。
