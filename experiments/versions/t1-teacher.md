# 动态教师与事后重标注联调

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 全链路联调

任务 1 · 关屉后把黑碗放到柜顶 · 流程联调 · [`t1-teacher-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-teacher-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-teacher-v1.zip) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 12

训练时两组都有在线教师。开启组额外学习核验过的子片段。训练前起点见 [14 同机初评](t1-baseline.md)，定位异常可查 [15 换件诊断](t1-swap.md)。

**联调目标**　检查选令、局后审核、更新和撤教师评测能否跑通。各组的动作与回放随训练分化，不能据此判断重标注是否有效。单独验证请看 [B1](../B_language_relabel/B1_fixed_replay/README.md)。

## 实验设计

- 在训练种子 621 和 622 下分别开启和关闭事后重标注，四组都每 10 步询问一次教师。
- 每组独立采集并完成 64 次联合更新，终测只给主令，同时检查单独 VLA 和完整 EXPO。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`run1.py`](../B_language_relabel/B2_online_pipeline/train/12_动态联调/bundle/run1.py) | 读取分支种子和重标开关 |
| [`cycle.py`](../B_language_relabel/B2_online_pipeline/train/12_动态联调/bundle/cycle.py) | 采集轨迹并执行闭环评测 |
| [`optimize.py`](../B_language_relabel/B2_online_pipeline/train/12_动态联调/bundle/optimize.py) | 组织监督窗口和联合更新 |
| [`verify.py`](../B_language_relabel/B2_online_pipeline/train/12_动态联调/verify.py) | 核对回放、教师决定与评测配对 |

## 备注与比较限制

- 关闭重标注仍保留在线教师。首次更新后各组继续独立采集，比较中包含回放分布变化。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 191 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-teacher-v1/experiments/snapshot.json) 为准。

本版保留单卡动态引导、三卡准备脚本和早期标注工具中用于构建教师对照的代码。部署入口在 `six_gpu/demo/bundle/`。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-teacher-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-teacher-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
