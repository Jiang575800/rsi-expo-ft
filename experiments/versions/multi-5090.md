# 五张 RTX 5090 的三任务接续

[工具](../tools/README.md) · 调度工具

多任务 · 训练调度 · 调度 · [`multi-5090-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/multi-5090-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/multi-5090-v1.zip) · [全部实验](README.md)

[通用调度](README.md) · 原编号 30

只负责调度，不计入三条路线的模型效果对照。

**研究问题**　怎样在同一套资源和准入规则下筛选三项组合任务，并依次安排训练？

## 实验设计

- 先核验任务 28 的退出状态和终测摘要，再检查五张卡是否空闲。
- 按任务 5、63、45 的顺序微调并初评。成功 3 至 9 局的任务进入双关队列，优先调度成功 3 至 5 局的任务。
- 开启在线教师与事后重标注前，单独核对双关完成回执和子命令菜单。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`queue.py`](../tools/5090三任务接续/queue.py) | 核验前置条件、筛选任务并调度阶段 |
| [`prepare.py`](../tools/5090三任务接续/prepare.py) | 准备并校验资源 |
| [`libero90_task5.json`](../tools/5090三任务接续/configs/libero90_task5.json) | 给出任务 5 的训练和评测配置 |
| [`libero90_task5.json`](../tools/5090三任务接续/menus/libero90_task5.json) | 给出任务 5 的候选子命令 |

## 备注与比较限制

- 三个任务串行调度。队列中的任务列表只说明计划范围，不能据此判断完成情况。
- 需要前序运行环境、官方权重和示范资源。双开阶段另需教师服务与菜单确认。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 8 份文件。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/multi-5090-v1/experiments/snapshot.json) 为准。

请另备任务资产、示范、权重和前序队列回执。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../multi-5090-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/multi-5090-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
