# 独立动作种子的留出评估

现归入 [C5](../C_expo_base/C5_online_rl/README.md)。

任务 5 · 布丁入屉并关屉 · 留出评估 · [`t5-holdout-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-holdout-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-holdout-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 28

**研究问题**　环境初态保持不变时，更换动作随机种子会怎样影响各检查点的相对表现？

## 实验设计

- 固定环境种子 42，把初态 20–49 分到三张卡上。计划使用动作种子 1042、2042 和 3042。
- 对比新旧组第 60 局以及新组训练前和第 180 局的完整 EXPO。每 5 步重新规划，每局最多 200 步。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`holdout.py`](../C_expo_base/C5_online_rl/evaluation/28_独立动作种子/holdout.py) | 划分初态、重载模型并执行评估 |
| [`stage.py`](../C_expo_base/C5_online_rl/evaluation/28_独立动作种子/stage.py) | 准备评估程序及其运行目录 |
| [`test_holdout.py`](../C_expo_base/C5_online_rl/evaluation/28_独立动作种子/test_holdout.py) | 检查评估协议和分片约束 |

## 备注与比较限制

- 只做推理，不调用教师。补测按相同种子和初态配对，单独报告，不并入原主评估。
- 计划覆盖的组合数不代表实际完成量，应依据逐局记录核对。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 110 份文件，导出时还原 `output/` 下的 102 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-holdout-v1/experiments/snapshot.json) 为准。

保留双卡旧版和三卡新版的驱动，便于对照核验。需要分别准备待评估的模型断点。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-holdout-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-holdout-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
