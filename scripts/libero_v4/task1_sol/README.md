# 任务 1 的混合 SFT 四组对照

这份代码保存 2026 年 12 月 9 日启动的 LIBERO-90 任务 1 实验。常规 V4 入口保留原有教师设置。本目录导出独立的双关版和 Sol 版，后者只把在线决策切换为 GPT-6.2 Sol low。菜单审核和事后重标注沿用 GPT-6.2 Astra。

## 实验口径

- 从同一份 π0.5 混合 SFT 的第 1,000 步权重开始。50 条完整示范，另有 50 条 CLOSE 和 49 条 PUT。每批配比为 4、2、2，在线回放从前 30 条完整示范开始。
- 先双关，再双开、仅在线、仅重标注。五张 5090，主批量 65、附加批量 15、种子 42。各组 10,000 个控制步，预热 10 个完整回合，每 40 个有效控制步更新一次。每局上限 250 步。
- 在线组从第 0 步开始，每 5 个控制步调用一次 Responses。输入当前双视角、八维状态、主命令、短指令、上次选择、步数和完成判据。学生只收到选中的短句。当前实验未使用额外参考图。
- 各组在初态 20 至 49 上用主命令独立终测。验收检查教师调用数为零、训练使用的权重、每个动作块的实际语言及重标注模型。

## 还原代码

在保留提交 `a6cab04` 的仓库根目录运行。输出目录应在仓库外且尚不存在。

```bash
python3 scripts/libero_v4/task1_sol/export_run.py "$RUN"
cd "$RUN"
```

`code/` 来自上述 Git 提交。`sol-code/` 由同一版本应用 `teacher.patch`、加入选令与费用模块生成。导出时对五个差异文件逐个检查 SHA-256。补丁只适用于该基线。工作区中的密钥、审核回执、费用账本、日志、数据集与模型没有打包进仓库。导出不会连接 API 或启动训练。

## 外部资源

启动脚本按本轮 Linux 主机环境编写，机器上的私有路径改为以下环境变量。另需原版 LIBERO、OpenPI 和对应的训练依赖。各路径使用绝对路径。

| 环境变量 | 资源 |
|---|---|
| `RSI_RUNTIME_ROOT` | 包含 `runtime/env`、`runtime/compat`、`sources` 与 `libero-config` 的运行环境，具体布局见 `env.sh` |
| `RSI_PAIR_DIR` | 上一轮 `mixed-sft-1208/paired-decision-01` 目录，包含 `visual-menu-v1` 和 `results`，同级 `mix8` 存放微调回执与权重，任务根目录下的 `expert-hindsight` 存放原始示范 |
| `RSI_OFFICIAL_DIR` | 包含官方归一化资产 `assets/physical-intelligence/libero` 的目录 |
| `RSI_TEACHER_BUDGET` | 已有的 V4 共享账本，原上限 20 美元 |
| `RSI_TEACHER_PROXY` | 受信任的本机代理地址，默认端口 7890 |

## 预览与核验

```bash
bash env.sh ../prepare.py
bash env.sh ../menus.py
RSI_CODE=sol-code bash env.sh ../check_route.py
```

上面三步核验资产、预览已审核的三组菜单并使用模拟响应检查指令切换。`check_real.py` 和 `check_route.py --live` 会调用付费接口，凭据均从标准输入读取。不要在命令行或日志中写入密钥。

## 训练与队列

`bash base.sh` 独立启动双关。教师队列需依照仓库 AGENTS.md 人工核对本次菜单。仅在确认三份当前目录回执和累计 35 美元额度后运行下列步骤。已有实验必须沿用原来的账本和补充账本，新目录不会继承其他目录的补充支出。不要在多个目录重复建立同一笔额度。

```bash
RSI_CODE=sol-code bash env.sh ../activate.py \
  --approve-both "$BOTH_APPROVAL" --approve-decision "$DECISION_APPROVAL" \
  --approve-hindsight "$HINDSIGHT_APPROVAL" --approved-total-usd 35
RSI_CODE=sol-code bash env.sh ../queue_task1.py --check
```

确认双关已持有 GPU 锁或已经完成，再将密钥通过受保护的标准输入传给 `RSI_CODE=sol-code bash env.sh ../start.py`。使用 `RSI_CODE=sol-code bash env.sh ../report.py` 读取当前进度。每组的 `episodes.jsonl`、`training-summary.json`、`evaluation.json` 分别记录逐局训练、训练汇总和终测结果。队列对通过核验的各组写入独立的 `.verified.json` 文件。
