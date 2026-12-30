# 停滞现场复判

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 复判 · [`t1-review-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-review-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-review-v1.zip) · [全部实验](README.md)

[在线引导](guidance.md) · 原编号 01

**研究问题**　重新判断是否切换指令，能否帮助机器人在关屉后转向黑碗？

## 实验设计

- 按候选编号核对历史现场，在相同切点比较继续主令和改用放碗短令两条轨迹。
- 视觉教师只看双视角观察图，人工复判独立记录。只对编号完全匹配的现场复算选路结果。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`pair_audit.py`](../A_online_guidance/A1_guidance_effect/analysis/01_复核/pair_audit.py) | 核对已有配对轨迹 |
| [`复用审计.py`](../A_online_guidance/A1_guidance_effect/analysis/01_停滞现场/复用审计.py) | 检查现场来源与复用条件 |
| [`panel.py`](../A_online_guidance/A1_guidance_effect/analysis/01_复核/panel.py) | 在固定候选上复核视觉选令 |
| [`复判复算.py`](../A_online_guidance/A1_guidance_effect/analysis/01_复判/复判复算.py) | 按人工复判匹配历史分支 |

## 备注与比较限制

- 复算依赖原始轨迹和人工记录。历史分支只能回答已有切点上的选令问题。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 108 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-review-v1/experiments/snapshot.json) 为准。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-review-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-review-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
