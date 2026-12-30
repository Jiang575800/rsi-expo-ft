# 种子 622 的组件交叉评估

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 附录诊断

任务 1 · 关屉后把黑碗放到柜顶 · 交叉评估 · [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[种子 621 同机初评](t1-baseline.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 15 的完整 B2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment B2
python3 -B experiments/snapshot.py --experiment B2 --export ../B2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
