# 三卡 C 组在线训练 180 局

现归入 [C5](../C_expo_base/C5_online_rl/README.md)。

任务 5 · 布丁入屉并关屉 · 在线训练 · [`t5-triple-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-triple-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-triple-v1.zip) · [全部实验](README.md)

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

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 99 份文件，导出时还原 `output/` 下的 97 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-triple-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-triple-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-triple-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
