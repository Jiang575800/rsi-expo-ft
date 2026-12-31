# 固定回放池的采样分布对照

现归入 [C1.1](../C_expo_base/C1_vla/C1.1_replay_bc/README.md)。

任务 5 · 布丁入屉并关屉 · 采样对照 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 21

**研究问题**　固定训练预算后，初态分布和动作阶段分布能否解释混合回放带来的差异？

## 实验设计

- 以整条轨迹划分训练和增量验证数据，按原回放绝对起点构造每轮 130 批、每批 65 个窗口的清单。
- E1 用示范填充，E2 保留原在线分布，E3 和 E4 分别调整初态和阶段分布，E5 同时调整两者。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`controller.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/21_固定池/controller.py) | 调度固定池各训练组 |
| [`plan.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/21_固定池/plan.py) | 分割轨迹并配平初态和动作阶段 |
| [`fixed_bc.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/21_固定池/fixed_bc.py) | 按固定起点训练行为克隆策略 |
| [`masked_bc.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/21_固定池/masked_bc.py) | 运行逐动作损失屏蔽对照 |

## 备注与比较限制

- 清单保存的是抽样索引，训练还需要对应的回放内容和模型起点。
- 后续按动作屏蔽损失的对照应与调整抽样分布的组别分开比较。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 21 的完整 C1.1 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.1
python3 -B experiments/snapshot.py --experiment C1.1 --export ../C1.1-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
