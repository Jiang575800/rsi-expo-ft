# 单卡稀疏语言引导

现归入 [A2](../A_online_guidance/A2_visual_teacher/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 采集 · [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) · [全部实验](README.md)

[在线引导](guidance.md) · 原编号 02

**研究问题**　让教师根据本局画面选择介入时刻，比借用另一局的介入时刻更有效吗？

## 实验设计

- 冻结策略，在第 85、100、115、140、165 步设置候选询问点。首次选择放碗后，最多执行 50 步短令。
- 将 30 个布局配成 15 对，比较全程主令、互换介入时刻、按本局画面介入三种条件。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`drive_run.py`](../A_online_guidance/A2_visual_teacher/evaluation/02_稀疏引导/drive_run.py) | 安排单卡对照批次 |
| [`sparse.py`](../A_online_guidance/A2_visual_teacher/evaluation/02_稀疏引导/sparse.py) | 执行三组策略并核对介入计划 |
| [`rsi_single.py`](../A_online_guidance/A2_visual_teacher/evaluation/02_稀疏引导/rsi_single.py) | 校验冻结权重与推理环境 |
| [`analysis_run.py`](../A_online_guidance/A2_visual_teacher/evaluation/02_稀疏引导/analysis_run.py) | 按布局和种子汇总轨迹 |

## 备注与比较限制

- 配对局可能在借来的介入时刻前结束，复核时要区分计划时刻和实际切换。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 02 的完整 A2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment A2
python3 -B experiments/snapshot.py --experiment A2 --export ../A2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
