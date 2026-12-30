# 种子 621 同机初评

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 同机初评

任务 1 · 关屉后把黑碗放到柜顶 · 初评 · [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[成功轨迹的 Q 引导动作重标](t1-q.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 14 的完整 B2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment B2
python3 -B experiments/snapshot.py --experiment B2 --export ../B2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
