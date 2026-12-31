# C5 冻结 VLA 后，在线 EXPO 能否从早期退化中恢复？

[三条路线](https://github.com/Jiang575800/rsi-expo-ft#readme)　[下载 C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0)　[数据表](results/训练与留出汇总.csv)　[配置与源码清单](configs/experiment.json)

C1 研究 VLA 应该模仿哪些动作，C2 单独检查在线学到的 Q 能否挑对动作。这里固定生成动作的 VLA，只训练动作评分、候选筛选、编辑器和温度。假设早期掉点与在线更新过强有关，降低更新强度、延长交互后，完整策略有可能重新超过冻结模型。

## 任务和对照

任务 5 要求 200 步内把布丁放入顶层抽屉并关好。两组从同一混合微调第 999 步出发，保留 30 条专家示范，训练种子 842，预热 10 局，每五步重新规划，关闭教师与辅助重标注。

| 训练设置 | 26 双卡旧组 | 27 三卡 C 组及 29 续训 |
| --- | --- | --- |
| 全局批量 | 65 | 32 |
| 外层更新 | 每累计 40 步一次，局末执行 | 每完整局三次 |
| 每次更新中训练 Q 的次数 | 20 | 10 |
| Q 和编辑器学习率 | 均为 0.0003 | 均为 0.0001 |

双卡原计划 180 局，完成 85 局后停止，最后完整评估在第 60 局。三卡先跑 180 局，再从磁盘断点续至 300 局。设备、批量、学习率和更新频率一起变化，无法单独归因。

## 留出评估

主评种子 42，初态 20–49，每格为 30 局中的成功数。单独执行冻结 VLA 的第一条候选始终成功 24 局。完整 EXPO 从八条基础候选和八条编辑候选中按 Q 选取。

| 时点 | 双卡完整 EXPO | 三卡完整 EXPO |
| --- | ---: | ---: |
| 初始 | 21 | 21 |
| 第 32 次外层更新 | 7 | 14 |
| 第 60 局 | 18 | 9 |
| 第 120 局 | — | 22 |
| 第 180 局原测 | — | 19 |
| 第 180 局重载 E180R | — | 17 |
| 第 210 局 | — | 21 |
| 第 240 局 | — | 14 |
| 第 270 局 | — | 26 |
| 第 300 局 | — | 27 |

E180R 重载后的状态摘要与原进程不同，单列复测。28 在第 60 局把动作种子换为 1042，环境种子仍为 42，三卡为 11/30。双卡只配齐七个初态，双卡与三卡分别为 4/7 和 2/7。

## 如何解读

三卡第 60 局比双卡少成功九局，降低更新强度未能避免早期退化。第 300 局主评相对单测 VLA 救回四局、丢掉一局。同一权重改用环境和动作种子 842，附测为 22/30。训练累计成功 222/300，另行统计。单次训练确有后期回升，尚不能断言稳定达到九成。下一步应固定硬件、补独立训练种子，分别统计从未入屉和入屉后未关好。

![300 局在线训练和留出评估](results/训练与评估.png)

[测点说明、恢复差异及重绘方法](results/结果说明.md)

## 从哪里读代码

旧编号保留用于查阅原实验。表中先列主入口，再列同一流程的配置、执行与分析脚本。

| 旧版 | 用途 | 源码 |
| --- | --- | --- |
| [26](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-dual.md) | 双卡旧对照（85 局停止） | [`train180.py`](train/26_双卡历史对照/train180.py)　[`queue180.py`](train/26_双卡历史对照/queue180.py)　[`accept180.py`](train/26_双卡历史对照/accept180.py) |
| [27](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-triple.md) | 三卡 C 组在线训练 180 局 | [`train180.py`](train/27_三卡训练/train180.py)　[`queue180.py`](train/27_三卡训练/queue180.py)　[`accept180.py`](train/27_三卡训练/accept180.py)　[`qentry117.py`](../../shared/runtime/rsi-task5-q72-1217/qentry117.py) |
| [28](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-holdout.md) | 独立动作种子的留出评估 | [`holdout.py`](evaluation/28_独立动作种子/holdout.py)　[`stage.py`](evaluation/28_独立动作种子/stage.py)　[`test_holdout.py`](evaluation/28_独立动作种子/test_holdout.py) |
| [29](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-resume.md) | 三卡 C 组续训至 300 局 | [`run300.py`](train/29_三卡续训/run300.py)　[`disk300.py`](train/29_三卡续训/disk300.py)　[`train300.py`](train/29_三卡续训/train300.py)　[`prepare300.py`](train/29_三卡续训/prepare300.py) |
| 29 | 整理曲线 | [`整理曲线.py`](train/29_三卡续训/整理曲线.py) |
| 29 | 学习曲线 | [`学习曲线.py`](train/29_三卡续训/学习曲线.py) |
| 29 | 核对断点 | [`核对断点.py`](train/29_三卡续训/核对断点.py) |
| 29 | 逐初态对比 | [`逐初态对比.py`](train/29_三卡续训/逐初态对比.py) |

## 在仓库根目录核对和导出

使用 Python 3.12。第一条只读检查，第二条在仓库外新建目录。两条命令都不会启动训练或调用教师。

```sh
python3 -B experiments/snapshot.py --experiment C5
python3 -B experiments/snapshot.py --experiment C5 --export ../C5-v1.0-export
```

**复现实验还需要**　混合 SFT 权重、专家数据、回放和训练回执。29 必须接 27 的三卡断点，不能使用 26 的双卡入口。

按[导出与数据说明](../../README.md)在导出副本中运行。历史脚本按原路径查找依赖，直接移动或单独启动文件可能缺少相邻模块。旧版采用的实际参数以对应脚本为准。公开汇总可以复核表中数字，重新训练或逐局复演还需外部资产。

仅重绘留出曲线时，安装 PyMuPDF 后可直接从仓库根目录运行下列命令，无需模型或云端日志。

```sh
python3 -B experiments/C_expo_base/C5_online_rl/train/29_三卡续训/学习曲线.py --summary experiments/C_expo_base/C5_online_rl/results/训练与留出汇总.csv --output-dir ../C5-plots
```
