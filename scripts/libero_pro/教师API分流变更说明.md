# RSI 教师 API 分流变更说明

**变更日期：2026 年 11 月 28 日。** 此前，建菜单、在线选令和事后标注都通过 Responses 生成结构化 JSON。本次把**在线选令**接入 Decisions。建菜单和事后标注继续使用 Responses，机器人动作仍由 π0.5 生成。

## 三个操作各走哪条路径

| 实验阶段 | 代码入口 | API 与模型 | 教师的输入和输出 |
| --- | --- | --- | --- |
| 开始前拆分主任务 | `Teacher.build_menu()` | `/v1/responses`，使用配置的 Responses 模型 | 输入主任务文字，生成子任务 ID 和英文指令。程序加入代表完整指令的 `MAIN`，保存菜单供后续复用。 |
| 回合中选择下一条指令 | `Teacher.decision()` | `/v1/decisions`，固定使用 `gpt-6-luna` | 输入当前双相机画面、8 维机器人状态、主任务、上次选择和当前步数。菜单作为一道 `choice` 题的选项，返回一个 ID。 |
| 回合结束后重标注 | `Teacher.annotate()` | `/v1/responses`，使用配置的 Responses 模型 | 输入完整回合的有序抽帧和子任务菜单，返回事件列表。每个事件包含子任务 ID、操作开始帧和首次看到完成证据的帧。 |

在仓库的实验脚本中，`RSI_TEACHER_MODEL` 选择 Responses 模型，默认是 `gpt-6-astra`。例如配置为 `gpt-6-astra` 时，拆分和重标注使用 Astra，在线选令使用 Luna。训练机直连和通过本机中继发送请求，都遵循同一分流规则。[教师实现](../../expo_ft/subtasks/teacher.py) · [实验组开关](run_joint.sh) · [OpenAI Decisions 官方说明](https://developers.openai.com/api/docs/guides/decisions)

## 用白杯任务看一次在线选令

假设 `both` 组的一局已经执行了 25 步，机械臂还在执行“摆放白杯和布丁”这条主任务。

1. 当前配置每个规划块最多执行 5 个动作。完成 5 个块后，如果回合继续，driver 把最新画面和状态交给教师。
2. 教师把菜单编码成一道名为 `subtask_id` 的选择题。假设 Decisions 返回 `answers[0].choice = "PUT_WHITE_MUG_ON_PLATE"`，程序就取出该 ID 对应的英文指令，交给 π0.5 生成下一段动作。主回放用完整主指令记录这段经历及环境奖励。
3. 回合结束、归档进入标注批次后，Responses 教师回看画面，判断哪些子任务实际完成。归档代码把教师给出的帧号映射回真实动作，供策略更新使用。一次在线选择和一次事后完成标注可以有不同结论。

`decision` 组执行前两步；`hindsight` 组按完整主指令行动，之后做事后标注；`both` 组两种机制都开。三个启用教师的组均使用任务菜单。在线 `baseline`、独立 `sft` 评估以及各组的最终评估，教师调用数均为零。[回合与评估逻辑](../../expo_ft/libero_driver.py) · [动作窗口生成](../../expo_ft/subtasks/episodes.py)

## 怎样核对一次运行

| 到哪里看 | 看哪些字段 | 如何解读 |
| --- | --- | --- |
| 实验输出的 `teacher/decisions/*.json` | `episode`、`step`、`api`、`model`、`id`、`failure`、`local_only` | 正常的新决策记录为 `api="/v1/decisions"`、`model="gpt-6-luna"`。模型主动选 `MAIN` 时 `failure` 为空；拒答、无效回答或请求异常引发回退时，`id` 为 `MAIN` 且 `failure` 记录原因。 |
| 实验输出的 `training-summary.json` 或 `host-<步数>.json` | `settings.decision_route` 中的 `api`、`model`、`after_step` | 启用在线选令时，新训练的 `after_step` 为 0；首次从旧断点切换时，这个值是恢复时已完成的**全局环境步数**。后续续训保留该切换点。 |

菜单只有 `MAIN` 时程序直接选它，超过接口上限 255 个选项时程序本地回退。两种情况都记录 `local_only=true`、`model=null`，因此摘要中的选令次数可能多于付费 API 请求次数。相同输入也可复用已保存的决策。新决策的缓存标识包含 API 和模型，历史 Responses 决策有独立标识。[回执写入](../../expo_ft/subtasks/teacher.py) · [队列缓存与回执校验](../../expo_ft/subtasks/relay.py)

之前白杯实验的 `hindsight-实际标注样例.json` 中，`model="gpt-5.4-mini-2026-03-17"` 记录的是那次**事后标注教师**。比较新旧 `decision` 或 `both` 结果时，应同时注明在线教师使用的 API、模型和切换步数。

## 源码阅读顺序

1. 在 `request_api()` 看三个操作如何分流，再读 `decision()` 与 `_decisions()`，对照菜单如何进入 `questions`、选中的 ID 如何从 `answers` 返回。[teacher.py](../../expo_ft/subtasks/teacher.py)
2. 在 `collect_episode()` 找到 `menu[active]`，看新指令怎样进入策略；在 `run_training()` 找到 `decision_route`，看运行记录如何保留切换位置。[libero_driver.py](../../expo_ft/libero_driver.py)
3. 使用训练机队列时，沿 `queue_request() → process_one() → teacher.request_api()` 跟踪请求。核账脚本支持按原始摘要识别新旧请求。[relay.py](../../expo_ft/subtasks/relay.py) · [local_teacher.py](local_teacher.py) · [reconcile_teacher.py](reconcile_teacher.py)

## 验证

在仓库根目录、已安装测试依赖的 Python 环境中，可以运行以下离线测试。它们用模拟 HTTP 验证三个操作的路由、有效选项、拒答回退、重复请求复用和中继校验。

```bash
python -m pytest -q tests/test_rsi_decisions.py tests/test_rsi_relay.py
```

本次变更在本地验证，全套测试通过 121 项及 11 个子测试。实际付费 API 调用数为 0。该结果覆盖代码行为；远端部署状态和真实请求延迟需要以对应运行记录为准。[教师路由测试](../../tests/test_rsi_decisions.py) · [续训与评估测试](../../tests/test_rsi_joint_run.py)
