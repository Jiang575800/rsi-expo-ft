# 三卡 C 组在线训练 180 局

现归入 [C5](../C_expo_base/C5_online_rl/README.md)。

任务 5 · 布丁入屉并关屉 · 在线训练 · [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 27

**研究问题**　冻结 VLA 后，按完整回合结算更新的 EXPO 在不同训练阶段表现如何？

## 实验设计

- 单个进程在三张卡上分片，训练种子为 842。前 10 局预热，之后每个完整回合执行 3 次外层更新。
- 全局批量为 32，UTD 为 10，Critic 和 Actor 的学习率均为 0.0001。
- 在训练前、第 32 次更新和第 60、120、180 局评估。第 180 局对应 510 次外层更新。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`train180.py`](../C_expo_base/C5_online_rl/train/27_三卡训练/train180.py) | 生成三卡训练循环和评估逻辑 |
| [`queue180.py`](../C_expo_base/C5_online_rl/train/27_三卡训练/queue180.py) | 检查设备并调度 C 组 |
| [`accept180.py`](../C_expo_base/C5_online_rl/train/27_三卡训练/accept180.py) | 核对训练与终测记录 |
| [`qentry117.py`](../shared/runtime/rsi-task5-q72-1217/qentry117.py) | 提供采样、更新和状态核验函数 |

## 备注与比较限制

- 训练循环从配对驱动和早期 Q 实验代码动态生成。三卡续训依赖此版。
- 本版同时调整多项训练设置，不能把与双卡版的差异单独归于显卡数量。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 27 的完整 C5 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C5
python3 -B experiments/snapshot.py --experiment C5 --export ../C5-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
