# 同状态五步闭环分支

现归入 [C2](../C_expo_base/C2_action_quality/README.md)。

任务 5 · 布丁入屉并关屉 · 闭环评估 · [`t5-branch-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-branch-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-branch-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 20

两支都从同一状态开始，分别做原动作或新动作五步，再交给相同的冻结策略。测试的是执行时的作用，能否教好模型还要看 [21](t5-pool.md)。

**研究问题**　从完全相同的状态出发，保留原五步或由冻结策略重新生成，后续成功率有何差异？

## 实验设计

- 复演切点前的原动作，核对本体状态、物理状态和观测。
- 只改变切点处的五步，随后两支均由同一冻结混合 SFT 策略接管，并配对使用随机数。
- 近物阶段保留全部候选块，其余三个阶段按局抽样。常规切点重复 3 次，指定切点另做扩样。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`branch.py`](../C_expo_base/C2_action_quality/evaluation/20_闭环分支/branch.py) | 运行配对闭环仿真 |
| [`生成清单.py`](../C_expo_base/C2_action_quality/evaluation/20_闭环分支/生成清单.py) | 选出切点并登记指定复测位置 |
| [`policy.py`](../C_expo_base/C2_action_quality/evaluation/20_闭环分支/policy.py) | 提供冻结策略推理 |
| [`复核分支.py`](../C_expo_base/C2_action_quality/evaluation/20_闭环分支/复核分支.py) | 核验配对并汇总分阶段差值 |

## 备注与比较限制

- 差值按替代动作减原动作计算。同一局的多个切点共享历史，不能当成独立轨迹。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 90 份文件，导出时还原 `output/` 下的 90 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-branch-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-branch-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-branch-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
