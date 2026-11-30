# RSI 第三版 · LIBERO 单任务实验

本仓库用于 RSI（回合内目标引导探索）的机器人在线强化学习实验。当前主线是 `codex/libero-single-task-v3`。代码以标准 EXPO-FT 和官方 π₀.₅ LIBERO 权重为基础，研究训练时加入在线子任务选令和事后子任务监督，是否能提高策略在留出初态上只执行原始主命令时的成功率。

## 实验设计

| 阶段 | 做法 |
| --- | --- |
| LoRA SFT | 从官方 `pi05_libero` 检查点起步，用当前任务的 30 条示范和原始主命令进行监督微调。 |
| 预热评估（`sft-eval`） | 在 30 个留出初态上评估微调后的策略，记录在线训练前的表现。 |
| 双关（`baseline`） | 从同一份 LoRA 检查点做在线强化学习，关闭在线子任务选令和事后子任务监督。 |
| 双开（`both`） | 从同一份 LoRA 检查点起步，开启在线子任务选令，并把审核通过的子任务片段用于辅助监督。 |

双关和双开使用相同的环境交互预算，并在同一组留出初态上比较成功率。评估时关闭教师，策略只接收原始主命令。回合末更新和子任务数据准入规则见[第三版实验方案](configs/experiments/libero_v3/第三版实验方案.md)。

## 选择任务

| 套件 | 任务 | 清单 |
| --- | --- | --- |
| 原版 LIBERO-90 | 60 号，把左侧黑碗放进托盘 | [task60.json](configs/experiments/libero_v3/task60.json) |
| LIBERO-PRO `libero_10_swap` | 5 号，把书放进收纳架后隔间 | [pro_swap_task5.json](configs/experiments/libero_v3/pro_swap_task5.json) |

每次运行从一份 JSON 清单读取一个任务。切换已有任务时，传入对应的清单并使用独立输出目录。新增任务时，提交一份新清单，写明套件、任务编号、官方主命令、示范文件及 SHA-256、30 条示范编号和采集与评估初态。采集和评估使用同一套件，初态互不重叠。每个新任务从自己的 LoRA SFT 开始。

## 运行第三版

从仓库根目录执行配置检查，查看生效参数和四个阶段的命令。以下以 LIBERO-PRO 书房任务为例。

```bash
python -m scripts.libero_v3.run configs/experiments/libero_v3/pro_swap_task5.json check \
  --output /tmp/rsi-libero-v3-task5-check
```

正式运行需要与清单匹配的 LIBERO 或 LIBERO-PRO 环境、锁定版本的 OpenPI、对应的 HDF5 示范文件和官方 `pi05_libero` 检查点。示范根目录下应包含清单中 `demo_path` 指定的相对路径。双开阶段还需给本次输出目录下的教师队列启动 Mac 持久中继。环境路径、中继配置和逐阶段命令见[运行说明](scripts/libero_v3/运行说明.md)。

```bash
python -m scripts.libero_v3.run configs/experiments/libero_v3/pro_swap_task5.json all \
  --output /trisol/output/rsi-libero-pro-v3-task5-seed42 \
  --demo-root /绝对路径/示范根目录 \
  --official-checkpoint /绝对路径/pi05_libero
```

入口会核对已提交的实验配置、示范文件和权重，生成 `run-manifest.json` 与 `task.json`，并为各阶段保存评估结果或完成回执。`all` 也可替换为 `sft`、`sft-eval`、`baseline` 或 `both`，逐阶段执行。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| [`configs/experiments/libero_v3/`](configs/experiments/libero_v3/) | 任务清单、官方权重文件校验值和实验方案 |
| [`scripts/libero_v3/run.py`](scripts/libero_v3/run.py) | 清单校验、命令生成和分阶段运行 |
| [`scripts/libero_v3/sft.py`](scripts/libero_v3/sft.py) | 单任务数据转换与 LoRA SFT |
| [`expo_ft/libero_driver.py`](expo_ft/libero_driver.py) | LIBERO 在线采集、回放更新和留出评估 |
| [`expo_ft/subtasks/`](expo_ft/subtasks/) | 子任务菜单、在线选令、轮末标注和教师中继 |

## 上游来源与许可

本仓库源自 `pd-perry/expo-ft`。上游文档包含原论文的引用信息、DROID 真机配置和 Real-Time EXPO-FT 运行方法。[上游原始 README](https://github.com/pd-perry/expo-ft/blob/88e9219cb307eef56fd9f36bf66a2d1f20a9570a/README.md) · [EXPO-FT 论文](https://arxiv.org/abs/2605.25477) · [Real-Time EXPO-FT 论文](https://arxiv.org/abs/2609.18207) · [许可证](LICENSE)
