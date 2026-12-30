# 关屉后的介入时机

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 对照 · [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) · [全部实验](README.md)

[在线引导](guidance.md) · 原编号 03

**研究问题**　抽屉关稳后，立即提醒放碗还是再等一段时间更合适？

## 实验设计

- 每 5 步检查最近 5 步是否持续关屉，比较立即、延后 15 步和延后 30 步介入。
- 加入固定时刻和停滞判据对照。复演主令动作至切点，再用原局对应的动作随机键续跑。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`timing_run.py`](../A_online_guidance/A1_guidance_effect/evaluation/03_时机筛查/timing_run.py) | 定义切点与触发条件 |
| [`timing_branch.py`](../A_online_guidance/A1_guidance_effect/evaluation/03_时机筛查/timing_branch.py) | 复演相同前缀并执行分支 |
| [`timing_prefix.py`](../A_online_guidance/A1_guidance_effect/evaluation/03_时机筛查/timing_prefix.py) | 检查更换动作噪声的影响 |
| [`timing_report.py`](../A_online_guidance/A1_guidance_effect/evaluation/03_时机筛查/timing_report.py) | 按完整布局批次复算 |

## 备注与比较限制

- 规则只读决策时已有的物理量。按历史教师切点复演的批次与新采集批次分别统计。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[单卡稀疏语言引导](t1-guide.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 03 的完整 A1 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment A1
python3 -B experiments/snapshot.py --experiment A1 --export ../A1-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
