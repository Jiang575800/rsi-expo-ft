# 单卡稀疏语言引导

现归入 [A2](../A_online_guidance/A2_visual_teacher/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 采集 · [`t1-guide-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-guide-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-guide-v1.zip) · [全部实验](README.md)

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

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 130 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-guide-v1/experiments/snapshot.json) 为准。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-guide-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-guide-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
