# 成功轨迹的分段动作质量

现归入 [C2](../C_expo_base/C2_action_quality/README.md)。

任务 5 · 布丁入屉并关屉 · 分析 · [`t5-quality-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-quality-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-quality-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 18

**研究问题**　成功局中哪些动作阶段耗时较长，又有多少训练窗口反复覆盖这些阶段？

## 实验设计

- 从静置后的物体位置出发，逐步复演手、布丁和抽屉的运动。
- 末端距布丁中心不超过 40 毫米记为接近，布丁连续 5 帧升高至少 20 毫米时取首帧为提起时刻。
- 对照前 264 次更新的抽样记录，分别统计近物阶段的窗口起点与完整十步窗口。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`分段复算.py`](../C_expo_base/C2_action_quality/analysis/18_动作分段/分段复算.py) | 划分运动阶段并检查阈值敏感性 |
| [`复演布丁位置.py`](../C_expo_base/C2_action_quality/analysis/18_动作分段/复演布丁位置.py) | 提取逐步位姿和夹爪观测 |

## 备注与比较限制

- 同一窗口可以反复被抽到。耗时和采样次数只能帮助定位待复查的动作。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 80 份文件，导出时还原 `output/` 下的 78 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-quality-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-quality-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-quality-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
