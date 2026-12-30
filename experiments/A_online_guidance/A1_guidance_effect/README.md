# A1 机器人关好抽屉后，什么时候提醒它放碗？

[三条路线](https://github.com/Jiang575800/rsi-expo-ft#readme)　[下载 A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0)　[数据表](results/summary.csv)　[配置与源码清单](configs/experiment.json)

LIBERO-90 任务 1 要求顶层抽屉关闭、黑碗在柜顶，两项同时满足才算成功。机器人推完抽屉，有时还在柜边徘徊。我们想知道，等它停下来再提醒，还是刚关稳就提醒，更有利于完成整局？

## 怎么比较

冻结混合监督微调后的 π₀.₅。任务 1 每局最多 250 个控制步，每 5 步重规划，执行首个候选的前 5 步。同一布局和动作随机种子配对，只改变何时把完整指令换成“把黑碗放到柜顶”。短令最多持续 50 步，随后恢复主令。筛查和复验都把未触发的局计入分母。

- **旧 01，复看停滞现场。** 在人工筛出的 14 个关屉后进展缓慢的现场，短令使 50 步内碰到碗的局数从 8 增至 14，整局成功却从 11 降至 9。这批特选现场只能说明更快碰到碗未必能完成任务。
- **旧 03，筛选时机。** 30 个布局各用 8 个动作种子。全程主令成功 121/240，第 100 步发现已关屉且进展慢就提醒为 146/240，再等 15 步复查为 139/240。仿真器首次确认连续 5 步关稳就提醒为 154/240，选这条规则复验。
- **旧 04，换种子复验。** 同一批布局另用 23 个动作种子。以下各组对应同样的 690 局，未合并筛查成绩。

| 提醒方式 | 成功局数 | 成功率 |
| --- | ---: | ---: |
| 全程主令 | 345 | 50.00% |
| 借用另一布局的介入时刻 | 332 | 48.12% |
| 本局关稳后提醒 50 步 | 402 | 58.26% |
| 本局关稳后持续提醒至终局 | 409 | 59.28% |

本局短令相对主令救回 105 局、损失 48 局，净增 **8.26 个百分点**，按布局重采样的 95% 区间为 4.20 至 12.32 个百分点。持续提醒额外多赢 7 局，差异仍不确定。

## 适用范围

任务 5 在布丁入屉后切到关屉提示，成功从 606/780 降到 582/780。物体入屉时，夹爪可能还没退出来，需另行验证。任务 2 和 63 也未显示一致的明显增益。A2 接着检验相机能否识别任务 1 的切换时刻。

## 从哪里读代码

旧编号保留用于查阅原实验。表中先列主入口，再列同一流程的配置、执行与分析脚本。

| 旧版 | 用途 | 源码 |
| --- | --- | --- |
| [01](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-review.md) | 停滞现场复判 | [`pair_audit.py`](analysis/01_复核/pair_audit.py)　[`复用审计.py`](analysis/01_停滞现场/复用审计.py)　[`panel.py`](analysis/01_复核/panel.py)　[`复判复算.py`](analysis/01_复判/复判复算.py) |
| [03](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-timing.md) | 关屉后的介入时机 | [`timing_run.py`](evaluation/03_时机筛查/timing_run.py)　[`timing_branch.py`](evaluation/03_时机筛查/timing_branch.py)　[`timing_prefix.py`](evaluation/03_时机筛查/timing_prefix.py)　[`timing_report.py`](evaluation/03_时机筛查/timing_report.py) |
| [04](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-stage.md) | 阶段切换的跨任务检验 | [`stage_run.py`](evaluation/04_跨任务复验/stage_run.py)　[`stage_model.py`](evaluation/04_跨任务复验/stage_model.py)　[`stage_worker.py`](evaluation/04_跨任务复验/stage_worker.py)　[`stage_report.py`](evaluation/04_跨任务复验/stage_report.py) |

## 在仓库根目录核对和导出

使用 Python 3.12。第一条只读检查，第二条在仓库外新建目录。两条命令都不会启动训练或调用教师。

```sh
python3 -B experiments/snapshot.py --experiment A1
python3 -B experiments/snapshot.py --experiment A1 --export ../A1-v1.0-export
```

**复现实验还需要**　仿真布局、停滞现场、冻结策略、配对种子和任务菜单。先看 04 的跨任务报告，再回看 01 和 03 如何选时。

按[导出与数据说明](../../README.md)在导出副本中运行。历史脚本按原路径查找依赖，直接移动或单独启动文件可能缺少相邻模块。旧版采用的实际参数以对应脚本为准。公开汇总可以复核表中数字，重新训练或逐局复演还需外部资产。
