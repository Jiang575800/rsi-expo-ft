# 动作重标与 Q 软蒸馏复核

现归入 [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md)。

任务 5 · 布丁入屉并关屉 · 复核 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 25

**研究问题**　将候选筛选和筛选后的概率加权拆开后，各自带来多少增量？

## 实验设计

- 在同一批已通过门控的起点上，对比原动作、全部候选均匀抽样、筛后均匀抽样、最高分和按 Q 加权抽样。
- 按候选分支复算选择概率，再核查固定池的训练标签、抽样次数及按初态配对的评估。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`relabel_check.py`](../C_expo_base/C1_vla/C1.3_q_relabel/analysis/25_软蒸馏/relabel_check.py) | 复算候选策略、训练输入和配对差值 |
| [`test_relabel.py`](../C_expo_base/C1_vla/C1.3_q_relabel/analysis/25_软蒸馏/test_relabel.py) | 验证概率计算及抽样约束 |

## 备注与比较限制

- 脚本只读取既有分支与训练记录。筛后均匀抽样的输入核验不能替代实际训练后的评估。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 25 的完整 C1.3 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.3
python3 -B experiments/snapshot.py --experiment C1.3 --export ../C1.3-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
