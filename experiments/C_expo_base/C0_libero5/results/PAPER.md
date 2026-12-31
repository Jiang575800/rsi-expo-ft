# 图 7 参考读数与复核方法

本表取自 Dong 等人的 [FASTER: Value-Guided Sampling for Fast RL，图 7，第 9 页](https://arxiv.org/pdf/2604.19730#page=9)。比较对象是上排灰褐色的普通 EXPO。橙色代表 FASTER-EXPO，下排横轴是计算量，均不参与读取。

[官方任务表](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/benchmark/libero_suite_task_map.py#L50-L140) 的 LIBERO-90 编号从 0 起。任务 29 和 2 的指令相同，所处厨房场景不同。

| 任务 | 场景与目标 | 图中初测约 | 图中最后一个完整测点约 | 该点步数 | 可见测点数 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 29 | 厨房 5，把黑碗放进顶层抽屉 | 60.0% | 100.0% | 60,000 | 31 |
| 28 | 厨房 5，关上顶层抽屉 | 56.7% | 100.0% | 18,000 | 10 |
| 60 | 客厅 4，把左边的黑碗放进托盘 | 65.0% | 98.3% | 34,000 | 18 |
| 79 | 书房 2，把书放进收纳架左格 | 70.0% | 97.5% | 20,000 | 11 |
| 2 | 厨房 10，把黑碗放进顶层抽屉 | 88.3% | 96.7% | 16,000 | 9 |

[论文第 6 页](https://arxiv.org/pdf/2604.19730#page=6) 按原始 π0.5 策略的表现选择任务。筛选时的 40%–60% 与图 7 中完整 EXPO 的初测口径不同。[附录 B 第 16 页](https://arxiv.org/pdf/2604.19730#page=16) 报告在线训练预算 100,000 步。图中末点早于这一上限，不能用来推断 100,000 步的成绩。

[作者公开脚本](https://github.com/alexanderswerdlow/faster_vla/blob/9cff3db0a8c687377c6b80045d2e0820dcfc547a/scripts/libero/run_plain_expo_libero.sh) 先做初测，每 2,000 步评估 20 局。[训练循环](https://github.com/alexanderswerdlow/faster_vla/blob/9cff3db0a8c687377c6b80045d2e0820dcfc547a/train_robo.py#L479-L563) 的一步对应一次动作块调用，每次可[执行 1–10 个仿真动作](https://github.com/alexanderswerdlow/faster_vla/blob/9cff3db0a8c687377c6b80045d2e0820dcfc547a/faster/train_robo_env_utils.py#L186-L240)。论文横轴写作 Env Steps，在同一数字上比较论文与脚本测点属于近似对齐。作者各次运行的种子和逐局结果未随曲线提供，不能根据图中小数倒推出精确成功局数。

## 复核

下载[原 PDF](https://arxiv.org/pdf/2604.19730v1)，使用 PyMuPDF 1.27.2.3 读取第 9 页五个面板的刻度、裁切框和 EXPO 折线。脚本只保留图框内的完整折点。表中 step 表示横轴数值，rate 为成功比例，保留三位小数对应 0.1 个百分点的显示精度。

```sh
python3 -B ../analysis/read_figure7.py FASTER.pdf > check.csv
diff -u paper.csv check.csv
```
