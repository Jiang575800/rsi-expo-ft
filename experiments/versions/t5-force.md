# FORCE 候选动作重标

现归入 [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md)。

任务 5 · 布丁入屉并关屉 · 动作重标 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 23

**研究问题**　在固定成功回放中，替换部分动作标签是否优于保留或屏蔽这些标签？

## 实验设计

- 在成功局的五步边界用冻结 SFT 重新生成 4 个候选，核对候选起点与原回放状态。
- 候选均分高于原动作 Q 值时，比较按 Q 加权抽样、打乱权重、选最高分和屏蔽。
- 仅对同起点十步窗口的前五步调整监督，保留其余位置的原标签。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`ftrain.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/23_FORCE/ftrain.py) | 加载固定池并执行各组训练 |
| [`fcandidate.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/23_FORCE/fcandidate.py) | 生成和核验同状态候选 |
| [`floss.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/23_FORCE/floss.py) | 构造替换标签及逐动作损失 |
| [`fbranch.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/23_FORCE/fbranch.py) | 在环境中比较候选动作分支 |

## 备注与比较限制

- 重标只用于行为克隆损失，环境转移和原始奖励保持不变。
- U 组重排候选权重，与后续直接按均匀概率复算的实现有区别。
- 导出时保留固定池清单和闭环分支清单。Q 目录同时放入固定池的 metrics.py、fixed_bc.py 和 plan.json，供脚本按原路径核验。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[冻结 Q 评分与监督筛选](t5-q.md)的复用代码，无需另行下载。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 23 的完整 C1.3 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.3
python3 -B experiments/snapshot.py --experiment C1.3 --export ../C1.3-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
