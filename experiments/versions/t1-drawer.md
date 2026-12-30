# 逐次视觉判断关屉

现归入 [A2](../A_online_guidance/A2_visual_teacher/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 采集 · [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[阶段切换的跨任务检验](t1-stage.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 07 的完整 A2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment A2
python3 -B experiments/snapshot.py --experiment A2 --export ../A2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
