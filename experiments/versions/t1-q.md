# 成功轨迹的 Q 引导动作重标

[C3](../C_expo_base/C3_q_relabel/README.md) · 更换动作标签

任务 1 · 关屉后把黑碗放到柜顶 · 离线微调 · [`t1-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-q-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-q-v1.zip) · [全部实验](README.md)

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
| [`engine.py`](../C_expo_base/C3_q_relabel/train/13_任务1动作重标/bundle/engine.py) | 加载训练后状态并执行离线微调 |
| [`study.py`](../C_expo_base/C3_q_relabel/train/13_任务1动作重标/bundle/study.py) | 核验成功窗口并定义候选筛选规则 |
| [`run1.py`](../C_expo_base/C3_q_relabel/train/13_任务1动作重标/bundle/run1.py) | 初始化独立离线分支 |

## 备注与比较限制

- 各组共用同一训练种子下的成功轨迹与抽样顺序。候选得分不代表实际执行后的成功与否。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 209 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-q-v1/experiments/snapshot.json) 为准。

本版已包含来自[动态教师与事后重标开关对照](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-teacher-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-q-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-q-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
