# 成功轨迹的 Q 引导动作重标

[C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md) · 更换动作标签

任务 1 · 关屉后把黑碗放到柜顶 · 离线微调 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 13

接续 [12 开启组](t1-teacher.md)的模型。这里调整的是要模仿的动作，和 [05–06](t1-scale.md) 只改训练文字的对照分开解释。

**研究问题**　成功轨迹中的原动作、按 Q 值选择的候选和随机候选，哪种更适合监督 VLA？

## 实验设计

- 从开启重标组第 64 次更新后的状态出发，再做 64 次离线 LoRA 更新，冻结其余在线组件。
- 比较成功窗口权重为零、保留原动作、按 Q 值抽样和均匀抽样四组。
- 当四个候选的平均 Q 值高于原动作时，两种替换组只改写十步窗口的前五步。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`engine.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/13_任务1动作重标/bundle/engine.py) | 加载训练后状态并执行离线微调 |
| [`study.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/13_任务1动作重标/bundle/study.py) | 核验成功窗口并定义候选筛选规则 |
| [`run1.py`](../C_expo_base/C1_vla/C1.3_q_relabel/train/13_任务1动作重标/bundle/run1.py) | 初始化独立离线分支 |

## 备注与比较限制

- 各组共用同一训练种子下的成功轨迹与抽样顺序。候选得分不代表实际执行后的成功与否。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[动态教师与事后重标注联调](t1-teacher.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 13 的完整 C1.3 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.3
python3 -B experiments/snapshot.py --experiment C1.3 --export ../C1.3-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
