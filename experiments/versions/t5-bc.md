# 固定回放的四组离线行为克隆

现归入 [C1.1](../C_expo_base/C1_vla/C1.1_replay_bc/README.md)。

任务 5 · 布丁入屉并关屉 · 离线训练 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 17

使用 [16](t5-audit.md) 的历史抽样次序，四组均从共同的混合 SFT 权重开始。固定已有数据，仅微调动作模型，避免新采集改变后续训练样本。

**研究问题**　控制抽样顺序后，在线成功动作、局部替换和学习率分别怎样影响 VLA？

## 实验设计

- 四组分别训练 LoRA，每批 65 个窗口，最多更新 264 次。
- A 只用示范，B 保留原始混合回放，C 只替换部分在线窗口。
- D 沿用 B 的抽样顺序，将学习率从 5×10⁻⁵ 降至 5×10⁻⁶。
- 在更新前以及第 32、64、130、264 次更新后按相同初态评估。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`run_queue.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/17_四组离线BC/run_queue.py) | 依次调度四组并汇总评测 |
| [`protocol.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/17_四组离线BC/protocol.py) | 校验批次长度和组间替换位置 |
| [`offline_bc.py`](../C_expo_base/C1_vla/C1.1_replay_bc/train/17_四组离线BC/offline_bc.py) | 执行固定回放 LoRA 更新 |
| [`复核.py`](../C_expo_base/C1_vla/C1.1_replay_bc/analysis/17_四组复核/复核.py) | 按初态复算阶段差异 |

## 备注与比较限制

- 训练需要双关审计生成的固定回放索引和原始回放。复核脚本读取已有快照。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 17 的完整 C1.1 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.1
python3 -B experiments/snapshot.py --experiment C1.1 --export ../C1.1-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
