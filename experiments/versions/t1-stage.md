# 阶段切换的跨任务检验

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 跨任务 · [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) · [全部实验](README.md)

[在线引导](guidance.md) · 原编号 04

**研究问题**　首个子目标完成后切换短令的策略，能否迁移到其他连续操作？

## 实验设计

- 覆盖任务 1、2、5、45、63，逐任务加载冻结权重和对应的子目标菜单。
- 每 5 步检查首阶段是否稳定达成，比较主令、本局触发和交换触发时刻，并保持各任务的原生成功条件。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`stage_run.py`](../A_online_guidance/A1_guidance_effect/evaluation/04_跨任务复验/stage_run.py) | 设置各任务判据和配对分支 |
| [`stage_model.py`](../A_online_guidance/A1_guidance_effect/evaluation/04_跨任务复验/stage_model.py) | 校验模型、任务菜单和步数上限 |
| [`stage_worker.py`](../A_online_guidance/A1_guidance_effect/evaluation/04_跨任务复验/stage_worker.py) | 验收同种子复演并启动单任务批次 |
| [`stage_report.py`](../A_online_guidance/A1_guidance_effect/evaluation/04_跨任务复验/stage_report.py) | 分任务汇总完成情况 |

## 备注与比较限制

- 触发依据来自仿真状态。任务 2 用双指接触且黑碗抬高至少 2 厘米作为首阶段判据。
- 任务 5 配置按摘要还原到 mixed-sft-holdout-30/task.json。跨任务复现还需另备任务 45 和 63 的任务清单、各任务冻结权重和验收回执。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[单卡稀疏语言引导](t1-guide.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 04 的完整 A1 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment A1
python3 -B experiments/snapshot.py --experiment A1 --export ../A1-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
