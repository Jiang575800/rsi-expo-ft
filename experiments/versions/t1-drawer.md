# 逐次视觉判断关屉

现归入 [A2](../A_online_guidance/A2_visual_teacher/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 采集 · [`t1-drawer-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-drawer-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-drawer-v1.zip) · [全部实验](README.md)

[在线引导](guidance.md) · 原编号 07

**研究问题**　每次重规划都观察抽屉，能否更准确地选中第一次放碗提示的时刻？

## 实验设计

- 每 5 步提交连续五幅外部与腕部相机合图，教师在已关闭、仍打开和看不清之间选择。
- 首次确认关稳后最多执行 50 步放碗短令，在 30 个布局上比较切换早晚和最终成败。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`schedule.py`](../A_online_guidance/A2_visual_teacher/evaluation/07_视觉判断/schedule.py) | 串联补图、判断和分支评测 |
| [`teacher.py`](../A_online_guidance/A2_visual_teacher/evaluation/07_视觉判断/teacher.py) | 构造五帧问题并解析视觉判断 |
| [`branches.py`](../A_online_guidance/A2_visual_teacher/evaluation/07_视觉判断/branches.py) | 核对原前缀并续跑新切点 |
| [`score.py`](../A_online_guidance/A2_visual_teacher/evaluation/07_视觉判断/score.py) | 统计首切误差及任务成败 |

## 备注与比较限制

- 切点与已核验的旧分支完全一致时才复用轨迹。新切点需从原动作前缀继续仿真。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 161 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-drawer-v1/experiments/snapshot.json) 为准。

本版已包含来自[阶段切换的跨任务检验](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-stage-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-drawer-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-drawer-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
