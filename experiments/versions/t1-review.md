# 停滞现场复判

现归入 [A1](../A_online_guidance/A1_guidance_effect/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 复判 · [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 01 的完整 A1 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment A1
python3 -B experiments/snapshot.py --experiment A1 --export ../A1-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
