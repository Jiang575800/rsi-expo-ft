# 双卡在线强化学习旧版

[C5](../C_expo_base/C5_online_rl/README.md) · 历史对照

任务 5 · 布丁入屉并关屉 · 在线训练 · [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 26

**研究问题**　延长在线交互后，冻结 VLA、原始混合监督和仅示范监督的表现如何变化？

## 实验设计

- 三组计划各训练 180 局，含 10 局预热。每累计 40 个有效环境步产生一次外层更新，在局末执行并保留余数。
- 全局批量为 65，UTD 为 20。分别评估首候选 VLA 与完整 EXPO。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`train180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/train180.py) | 定义旧版训练和分阶段评估 |
| [`queue180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/queue180.py) | 按组串行调度双卡训练 |
| [`accept180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/accept180.py) | 核对训练计数、断点和评估记录 |

## 备注与比较限制

- 180 局是原定预算。冻结组采集到第 85 局后停止，留下第 60 局评估。
- 本版与三卡 C 组入口同名，更新节奏和依赖的驱动不同。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 26 的完整 C5 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C5
python3 -B experiments/snapshot.py --experiment C5 --export ../C5-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
