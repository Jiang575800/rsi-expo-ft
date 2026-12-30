# 阶段切换的跨任务检验

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 跨任务 · [`t1-stage-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-stage-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-stage-v1.zip) · [全部实验](README.md)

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

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 139 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-stage-v1/experiments/snapshot.json) 为准。

本版已包含来自[单卡稀疏语言引导](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-guide-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-stage-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-stage-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
