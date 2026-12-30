# 种子 622 的组件交叉评估

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 附录诊断

任务 1 · 关屉后把黑碗放到柜顶 · 交叉评估 · [`t1-swap-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-swap-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-swap-v1.zip) · [全部实验](README.md)

[全链路联调](relabel.md) · 原编号 15

诊断附录。只在 [12](t1-teacher.md) 的种子 622 上交换训练前后的组件，不引入新的学习方法。

**研究问题**　训练前后分别替换 VLA 和其余在线组件时，整任务表现如何变化？

## 实验设计

- 固定种子 622 的重标开启组，交叉组合初始状态与更新 64 次后的 VLA 和其余组件。
- 复用训练前后两个完整模型的评测，在相同 30 个布局和两个动作种子下补测两种交叉组合。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`swap_proof.py`](../B_language_relabel/B2_online_pipeline/analysis/15_交叉诊断/bundle/swap_proof.py) | 定义组件来源与布局配对 |
| [`swap_restore.py`](../B_language_relabel/B2_online_pipeline/analysis/15_交叉诊断/bundle/swap_restore.py) | 逐张量恢复训练后状态 |
| [`cycle.py`](../B_language_relabel/B2_online_pipeline/analysis/15_交叉诊断/bundle/cycle.py) | 执行整机闭环评测 |

## 备注与比较限制

- 只做推理，关闭教师和训练。其余组件整体交换，无法单独归因到 Q 网络或动作编辑器。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 243 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-swap-v1/experiments/snapshot.json) 为准。

本版已包含来自[种子 621 同机初评](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-baseline-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-swap-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-swap-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
