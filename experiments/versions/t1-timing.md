# 关屉后的介入时机

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 对照 · [`t1-timing-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-timing-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-timing-v1.zip) · [全部实验](README.md)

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

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 147 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-timing-v1/experiments/snapshot.json) 为准。

本版已包含来自[单卡稀疏语言引导](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-guide-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-timing-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-timing-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
