# 独立动作种子的留出评估

现归入 [C5](../C_expo_base/C5_online_rl/README.md)。

任务 5 · 布丁入屉并关屉 · 留出评估 · [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

保留双卡旧版和三卡新版的驱动，便于对照核验。需要分别准备待评估的模型断点。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 28 的完整 C5 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C5
python3 -B experiments/snapshot.py --experiment C5 --export ../C5-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
