# 种子 621 同机初评

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 同机初评

任务 1 · 关屉后把黑碗放到柜顶 · 初评 · [`t1-baseline-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-baseline-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-baseline-v1.zip) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 14

这是 [12](t1-teacher.md) 的配套初评。训练前后需要逐个初态配对，仅凭总成功数相同无法确定是一批可比的现场。

**研究问题**　在相同运行环境下，怎样建立能够与训练后逐局配对的训练前基线？

## 实验设计

- 仅加载种子 621 对应的训练前模型，核对参数摘要、初始化配置和起始状态。
- 用 30 个留出布局和两个动作种子，分别执行单独 VLA 与完整 EXPO，全程只给主令。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`proof.py`](../B_language_relabel/B2_online_pipeline/evaluation/14_同机初评/bundle/proof.py) | 核对同机模型和评测输入 |
| [`run1.py`](../B_language_relabel/B2_online_pipeline/evaluation/14_同机初评/bundle/run1.py) | 配置只评测的初始化流程 |
| [`cycle.py`](../B_language_relabel/B2_online_pipeline/evaluation/14_同机初评/bundle/cycle.py) | 执行撤教师闭环评测 |

## 备注与比较限制

- 此版本只做初评。跨环境记录即使总成功数相同，也需核对状态指纹后才能逐局配对。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 224 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-baseline-v1/experiments/snapshot.json) 为准。

本版已包含来自[成功轨迹的 Q 引导动作重标](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-q-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-baseline-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-baseline-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
