"""逐块视觉拆解、固定菜单选令与整局视觉重标注。"""

import base64
import hashlib
import http.client
import ipaddress
import json
import logging
import os
import re
import struct
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import zlib
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np

from ._storage import digest, locked, read_json, write_json
from .budget import Budget, BudgetError
from .platform_proxy import PlatformProxy

_OPENAI_RESPONSES = "https://api.openai.com/v1/responses"
DECISION_API = "/v1/decisions"
DECISION_MODEL = "gpt-6-luna"
_DECISION_CONTEXT = 1_050_000
BUDGET_MODEL = "gpt-5.4-mini-2026-03-17"
ASTRA_MODEL = "gpt-6-astra"
ASTRA_62_MODEL = "gpt-6.2-astra"
ASTRA_MODELS = (ASTRA_MODEL, ASTRA_62_MODEL)
_V3_MENU_CONTRACT = "rsi-v3-menu-1"
_V3_REVIEW_PROTOCOL = "rsi-v3-menu-retry-1"
_V4_MENU_CONTRACT = "rsi-v4-menu-2"
_V4_REVIEW_PROTOCOL = "rsi-v4-menu-retry-2"
_VISUAL_MENU_CONTRACT = "rsi-v4-visual-menu-1"
_V3_ANNOTATION_CONTRACT = "rsi-v3-contiguous-segment-1"
_PROMPTS_PATH = Path(__file__).with_name("teacher_prompts.toml")
_OUTPUT_LIMITS = {"menu": 512, "annotate": 768, "guide": 128}
_ASTRA_OUTPUT_LIMITS = {"menu": 1024, "annotate": 1536, "guide": 512}
_ASTRA_CONTEXT = 1_050_000


class AstraInputCountError(ValueError):
    """Only the free count was attempted. No paid reservation or generation exists."""


def _billing_bounds(endpoint, model):
    # Standard GPT-5.4 mini is $0.75/$4.50 per million tokens. The ledger
    # charges ceilings ($1.65/$9.90) and discounts neither cached nor short inputs.
    if _is_official_endpoint(endpoint) and model == BUDGET_MODEL:
        return 400_000, 1_650_000, 9_900_000
    path = os.environ.get("RSI_TEACHER_TARIFF_FILE")
    if not path:
        raise BudgetError("Unpriced endpoint/model. Configure a verified ceiling before sending.")
    tariff = read_json(path)
    if tariff["endpoint"] != endpoint or tariff["model"] != model:
        raise BudgetError("Tariff does not match the configured endpoint and model")
    fields = ("context_tokens", "input_microusd_per_million", "output_microusd_per_million")
    if any(type(tariff.get(k)) is not int or tariff[k] <= 0 for k in fields):
        raise BudgetError("Invalid token or price upper bound")
    return tuple(tariff[k] for k in fields)


def _cost(input_count, output_count, input_rate, output_rate):
    if any(type(x) is not int or x < 0 for x in (input_count, output_count)):
        raise BudgetError("Invalid billable token usage")
    return (input_count * input_rate + output_count * output_rate + 999_999) // 1_000_000


def _astra_cost(input_count, output_count, model=ASTRA_MODEL):
    # 官方 Standard 美元/百万 token。长上下文价格适用于整笔请求。
    if type(input_count) is not int or input_count < 0:
        raise BudgetError("Invalid Astra input token count")
    input_rate, output_rate = {
        ASTRA_MODEL: (10_000_000, 50_000_000),
        ASTRA_62_MODEL: (8_000_000, 40_000_000),
    }[model]
    if input_count > 272_000:
        input_rate *= 2
        output_rate = output_rate * 3 // 2
    return _cost(input_count, output_count, input_rate, output_rate)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A Responses URL is a credential boundary. Follow-up requests would need
    # their own independently configured endpoint and credential.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_official_endpoint(url):
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname
    if not host or parts.username is not None or parts.password is not None or parts.fragment:
        raise ValueError("Invalid teacher endpoint URL")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
        raise ValueError("Teacher endpoints require HTTPS, except for loopback HTTP")
    port = parts.port  # Validate an explicitly supplied port.
    return (parts.scheme == "https" and host == "api.openai.com" and port in (None, 443)
            and parts.path == "/v1/responses" and not parts.query)


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _array(items):
    return {"type": "array", "items": items}


def _choice(values):
    return {"type": "string", "enum": sorted(values)}


def _text(value):
    return {"type": "input_text", "text": value}


def _menu_entries(subcommands):
    return [{"subtask_id": subtask_id, "instruction": command} for subtask_id, command in subcommands.items()]


def _parse_menu(main_command, answer):
    if not isinstance(answer, dict) or set(answer) != {"subtasks"} or not isinstance(answer["subtasks"], list):
        raise ValueError("Invalid task menu")
    menu = {"MAIN": main_command}
    for row in answer["subtasks"]:
        if not isinstance(row, dict) or set(row) != {"subtask_id", "instruction"}:
            raise ValueError("Invalid menu entry")
        identity, command = row["subtask_id"], row["instruction"]
        if (not isinstance(identity, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", identity)
                or identity in menu or not isinstance(command, str) or not command.strip()):
            raise ValueError("Invalid or duplicate menu entry")
        menu[identity] = command.strip()
    return menu


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


class VisualMenu(dict):
    """保持 ID 到短指令的映射。教师说明独立存放，不进入动作监督或重标注。"""

    def __init__(self, commands, guidance):
        super().__init__(commands)
        conditions = guidance.get("completion_conditions") if isinstance(guidance, dict) else None
        if (not isinstance(conditions, dict) or set(conditions) != set(commands) - {"MAIN"}
                or set(guidance) != {"task_description", "observation_guide", "completion_conditions"}
                or not all(_nonempty(s) for s in (guidance["task_description"], guidance["observation_guide"],
                                                 *conditions.values()))):
            raise ValueError("视觉菜单需要任务说明、读图指南和每个子命令的完成判据")
        self.guidance = guidance
        self.version = digest([list(self.items()), guidance])

    def validate(self):
        if self.version != digest([list(self.items()), self.guidance]):
            raise ValueError("视觉菜单的指令、顺序或完成判据已发生变化")


def _parse_visual_menu(main_command, answer):
    if (not isinstance(answer, dict) or set(answer) != {"task_description", "observation_guide", "subtasks"}
            or not isinstance(answer["subtasks"], list)):
        raise ValueError("缺少视觉任务说明或子命令")
    entries, conditions = [], {}
    for row in answer["subtasks"]:
        if (not isinstance(row, dict) or set(row) != {"subtask_id", "instruction", "completion_condition"}
                or not isinstance(row["subtask_id"], str)):
            raise ValueError("每个视觉子命令都需要一条对应的完成判据")
        entries.append(dict(subtask_id=row["subtask_id"], instruction=row["instruction"]))
        conditions[row["subtask_id"]] = row["completion_condition"]
    menu = _parse_menu(main_command, {"subtasks": entries})
    return VisualMenu(menu, dict(task_description=answer["task_description"],
                                 observation_guide=answer["observation_guide"], completion_conditions=conditions))


def _audit_outcome(audit, subcommands):
    """纯缺项触发补审，有明确语义异议则修订。"""
    if not isinstance(audit, dict):
        return "incomplete", "整组语义审核回执字段不完整", list(subcommands)
    reason = audit.get("reason")
    reason_valid = isinstance(reason, str) and bool(reason.strip())
    group_verdict = audit.get("complete")
    entries = audit.get("checks")
    malformed = (set(audit) != {"complete", "reason", "checks"} or type(group_verdict) is not bool
                 or not reason_valid or not isinstance(entries, list))
    objections = [reason] if group_verdict is False and reason_valid else []
    seen = set()
    for check in entries if isinstance(entries, list) else ():
        if (not isinstance(check, dict) or set(check) != {"subtask_id", "preserved", "reason"}
                or not isinstance(check["subtask_id"], str) or check["subtask_id"] not in subcommands
                or type(check["preserved"]) is not bool
                or not isinstance(check["reason"], str) or not check["reason"].strip()):
            malformed = True
            continue
        identity = check["subtask_id"]
        if identity in seen:
            malformed = True
        seen.add(identity)
        if check["preserved"] is False:
            objections.append(check["reason"])
    missing = [identity for identity in subcommands if identity not in seen]
    if objections:
        return "semantic_rejection", "；".join(dict.fromkeys(objections)), missing
    if malformed or missing:
        return "incomplete", "语义审核未为每条子命令给出唯一且完整的意见", missing
    return "approved", reason, []


def instruction_key(text):
    """归并大小写、空白和标点差异，保留单词与数字顺序。"""
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def _guide_instruction(result):
    """只校验回执格式，旧实验的原句仍需按原样复算。"""
    if not isinstance(result, dict) or set(result) != {"instruction"} or not isinstance(result["instruction"], str):
        raise ValueError("动态教师需要返回单条指令")
    instruction = result["instruction"].strip()
    if (len(instruction) > 160 or len(instruction.split()) > 20
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9 '-]*[.]?", instruction)):
        raise ValueError("动态教师须返回一条简短英文动作指令")
    if instruction_key(instruction) == ("main",):
        raise ValueError("动态教师须返回指令原文，不能返回菜单编号 MAIN")
    return instruction


_LIBERO_ACTION = r"(?:pick up|put|place|open|close|push|turn on|turn off|stack)"


def _libero_guide_instruction(result):
    """仅对新生成的指令应用 LIBERO 风格约束，允许原子任务沿用原句。"""
    text = " ".join(_guide_instruction(result).lower().removesuffix(".").split())
    if not re.match(rf"{_LIBERO_ACTION} [a-z0-9]", text):
        raise ValueError("请用 LIBERO 物体操作动词开头并指明对象")
    if re.search(r"\b(?:robots?|grippers?|arms?|hands?|wrists?|fingers?|end[ -]?effectors?|until|then|both)\b", text):
        raise ValueError("请只描述单个物体操作，省略机械臂动作和执行条件")
    # 同一物体的抓放是常见的单个技能。颜色和位置描述中的 and 也应保留。
    check = text
    if text.startswith("pick up "):
        check = re.sub(r" and (?:place|put) it ", " ", text, count=1)
    if re.search(rf"\band {_LIBERO_ACTION}\b", check):
        raise ValueError("请只给出当前阶段的动作")
    return text


def _v4_menu_error(menu):
    subcommands = [command for key, command in menu.items() if key != "MAIN"]
    if len(subcommands) < 2:
        return "至少需要两条不同动作阶段的子命令"
    normalized = [instruction_key(text) for text in subcommands]
    main = instruction_key(menu["MAIN"])
    if main in normalized:
        return "子命令复述了主命令，须写明具体的阶段动作与结束状态"
    if () in normalized or len(set(normalized)) != len(normalized):
        return "子命令有无实义文本或重复动作文本"
    return None


def _frozen_menu(record, main_command, model=None, *, contract=_V3_MENU_CONTRACT):
    menu = record["menu"]
    if record.get("version") != digest(menu) or menu.get("MAIN") != main_command:
        raise ValueError("Cached task menu differs from its frozen version")
    if model is not None:
        if record.get("contract") != contract or record.get("model") != model:
            raise ValueError("菜单审核协议或模型不匹配")
        subcommands = {key: value for key, value in menu.items() if key != "MAIN"}
        if _audit_outcome(record.get("audit"), subcommands)[0] != "approved":
            raise ValueError("缓存菜单未通过语义审核")
        if contract == _V4_MENU_CONTRACT:
            if error := _v4_menu_error(menu):
                raise ValueError(error)
            order = record.get("subtask_order")
            if not isinstance(order, list) or len(order) != len(subcommands) or set(order) != set(subcommands):
                raise ValueError("缓存菜单缺少有效的子命令顺序")
            ordered = {"MAIN": main_command, **{key: subcommands[key] for key in order}}
            if "guidance" in record:
                result = VisualMenu(ordered, record["guidance"])
                if record.get("visual_version") != digest([result.version, record.get("reference_hash")]):
                    raise ValueError("视觉菜单说明与锁定版本不符，请重新确认")
                return result
            return ordered
    return menu


def v4_menu_review(run_dir, main_command):
    """Read the validated menu and construct what the operator will approve."""
    menus = run_dir / "menus"
    visual = menus / (digest([_VISUAL_MENU_CONTRACT, ASTRA_62_MODEL, main_command]) + ".json")
    legacy = menus / (digest([_V4_MENU_CONTRACT, ASTRA_62_MODEL, main_command]) + ".json")
    record = read_json(visual if visual.exists() else legacy)
    menu = _frozen_menu(record, main_command, ASTRA_62_MODEL, contract=_V4_MENU_CONTRACT)
    review = {
        "run_dir": str(run_dir.resolve()),
        "contract": _V4_MENU_CONTRACT,
        "model": ASTRA_62_MODEL,
        "main_command": main_command,
        "subtasks": _menu_entries({key: value for key, value in menu.items() if key != "MAIN"}),
        "audit": record["audit"],
    }
    if visual.exists():
        if not isinstance(menu, VisualMenu):
            raise ValueError("视觉菜单缺少完成判据")
        review.update(contract=_VISUAL_MENU_CONTRACT, guidance=menu.guidance, reference_hash=record["reference_hash"])
    return dict(review, approval=digest(review))


def require_v4_menu_approval(run_dir, main_command, approval):
    path = run_dir / "menu-review.json"
    if not approval or not path.is_file():
        raise ValueError("双开需要先预览并确认主命令与子命令")
    review = v4_menu_review(run_dir, main_command)
    if approval != review["approval"] or read_json(path) != review:
        raise ValueError("确认摘要与本次预览菜单不符，请核对后再启动双开")
    menu = _parse_menu(main_command, {"subtasks": review["subtasks"]})
    return VisualMenu(menu, review["guidance"]) if "guidance" in review else menu


def _robot_state(observation):
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 8-dimensional LIBERO state")
    return state.tolist()


def _panel(observation):
    """A lossless PNG of one synchronized pair, fixed camera on the left."""
    left, right = (np.asarray(observation[key]) for key in ("image", "wrist_image"))
    if (left.ndim != 3 or left.shape[-1] != 3 or left.shape != right.shape
            or min(left.shape[:2]) < 1 or left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("Expected two equal-size uint8 RGB camera views")
    rgb = np.concatenate((left, right), axis=1)
    height, width = rgb.shape[:2]
    filtered = np.zeros((height, width * 3 + 1), dtype=np.uint8)
    filtered[:, 1:] = rgb.reshape(height, -1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(filtered.tobytes(), level=3)) + chunk(b"IEND", b""))
    return {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}


class DecisionExamples:
    """预先编码与视觉菜单绑定的专家示例。只发送当前阶段对应的一对图片。"""

    def __init__(self, menu, pairs):
        if not isinstance(menu, VisualMenu) or set(pairs) != set(menu) - {"MAIN"}:
            raise ValueError("每个视觉子任务需要一对完成前后的专家示例")
        menu.validate()
        self.menu_version = menu.version
        self._pairs = {}
        for tag, (before, after) in pairs.items():
            if any(view.get("prompt", menu["MAIN"]) != menu["MAIN"] for view in (before, after)):
                raise ValueError("专家示例与主任务不符")
            left, right = _panel(before), _panel(after)
            if left == right:
                raise ValueError("完成前后的专家示例不能相同")
            self._pairs[tag] = (left, right)

    def content(self, menu, tag):
        if not isinstance(menu, VisualMenu) or menu.version != self.menu_version:
            raise ValueError("专家示例与视觉菜单不符")
        before, after = self._pairs[tag]
        return [_text(f"专家示例 A，{tag} 未完成"), before.copy(),
                _text(f"专家示例 B，{tag} 已完成"), after.copy(), _text("当前观测 C，请只对这张图决策")]


class Teacher:
    """Pass request(operation, content, schema) for deterministic local testing."""

    def __init__(self, root, *, model=None, endpoint=None, api_key=None, request=None, menu_dir=None, v3_horizon=None,
                 transport=None, v4_menu=False):
        with _PROMPTS_PATH.open("rb") as source:
            self._prompts = tomllib.load(source)
        self.root = Path(root) / "teacher"
        # Separate experiment arms may share the frozen task menus while keeping
        # their per-episode decisions, snapshots and failure receipts independent.
        self.menu_dir = Path(menu_dir or os.environ.get("RSI_TEACHER_MENU_DIR") or self.root / "menus")
        self.model = model or os.environ.get("RSI_TEACHER_MODEL") or BUDGET_MODEL
        if v3_horizon is not None and (type(v3_horizon) is not int or v3_horizon < 1 or self.model != ASTRA_62_MODEL):
            raise ValueError("第三版教师需要正整数动作窗口长度和 gpt-6.2-astra")
        self.v3_horizon = v3_horizon
        self.menu_contract = _V4_MENU_CONTRACT if v4_menu else _V3_MENU_CONTRACT
        self.review_protocol = _V4_REVIEW_PROTOCOL if v4_menu else _V3_REVIEW_PROTOCOL
        self.reviewed_menu = v3_horizon is not None or v4_menu
        if v4_menu and self.model != ASTRA_62_MODEL:
            raise ValueError("第四版菜单需要 gpt-6.2-astra")
        self.endpoint = endpoint or os.environ.get("RSI_TEACHER_ENDPOINT", _OPENAI_RESPONSES)
        _is_official_endpoint(self.endpoint)
        self._opener = urllib.request.build_opener(_NoRedirect())
        self.api_key = api_key
        self.budget = None
        self._durable_requests = False
        self._proxy = None
        self.request = request or self.request_api
        if request is None:
            mode = transport or os.environ.get("RSI_TEACHER_TRANSPORT")
            if mode == "platform_proxy":
                from . import relay

                if not _is_official_endpoint(self.endpoint) or relay.configured_model() != self.model:
                    raise ValueError("平台代理须使用本次清单指定的官方教师模型与服务")
                path = Path(os.environ.get("RSI_TEACHER_BUDGET", ""))
                if not path.is_absolute():
                    raise BudgetError("平台教师需要已初始化的持久账本绝对路径")
                self.budget = Budget(path)
                self._proxy = PlatformProxy(os.environ.get("RSI_TEACHER_PROXY", ""), self.root, self.budget)
                self._durable_requests = True
                self.request = partial(self._proxy.request, request_api=self.request_api)
            elif mode not in (None, "stream"):
                raise ValueError("未知教师传输模式")
            elif os.environ.get("RSI_TEACHER_QUEUE"):
                from .relay import configured_model, queue_request
                if self.reviewed_menu and configured_model() != self.model:
                    raise ValueError("审核菜单需将 RSI_TEACHER_MODEL 设为 gpt-6.2-astra")
                self._durable_requests = True
                self.request = partial(queue_request, require_live=True) if self.reviewed_menu else queue_request
            elif os.environ.get("RSI_TEACHER_BUDGET"):
                self.budget = Budget(os.environ["RSI_TEACHER_BUDGET"])

    def close(self):
        if self._proxy is not None:
            self._proxy.close()

    def _reserve(self, bound, operation):
        if self._proxy is not None:
            self._proxy.prepare()
        return self.budget.reserve(bound, operation=operation)

    def _post_json(self, endpoint, key, payload):
        if self._proxy is not None:
            return self._proxy.post_json(endpoint, key, payload)
        request = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with self._opener.open(request, timeout=180) as response:
            return json.load(response)

    def request_api(self, operation, content, schema):
        """The wire format carries a choice menu for decision and an output schema for Responses."""
        if operation == "decision":
            return self._decisions(content, schema)
        return self._responses(operation, content, schema)

    def _decisions(self, content, menu):
        """Ask one fixed-menu choice question using the current text and camera evidence."""
        if not isinstance(menu, dict) or not 2 <= len(menu) <= 255:
            raise ValueError("Decisions requires 2 to 255 choices")
        if not all(isinstance(label, str) and isinstance(text, str) for label, text in menu.items()):
            raise ValueError("Expected text menu IDs and instructions")
        # Only credentials configured for OpenAI may be sent to this official endpoint.
        key = None
        if _is_official_endpoint(self.endpoint):
            key = self.api_key or os.environ.get("RSI_TEACHER_API_KEY")
        key = key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("An OpenAI credential is required for Decisions")
        if self.budget is None:
            raise BudgetError("A shared, initialized RSI_TEACHER_BUDGET is required for paid requests")
        prompts = self._prompts["decision"]
        instructions = prompts["instructions"]
        order = sorted(menu)
        if "MAIN" not in menu:
            context = json.loads(content[0]["text"])
            visual = "completion_conditions" in context
            instructions = self._decision_instructions(context)
            if context.get("subtasks_only") != digest(instructions):
                raise ValueError("子任务选令缺少匹配的提示版本")
            if visual:
                entries = context["subtasks"]
                order = [entry["subtask_id"] for entry in entries]
                if (len(order) != len(menu) or set(order) != set(menu)
                        or entries != _menu_entries({k: menu[k] for k in order})
                        or set(context["completion_conditions"]) != set(menu)):
                    raise ValueError("决策选项与完成判据不匹配")
        elif self.menu_contract == _V4_MENU_CONTRACT:
            instructions += prompts["v4"]
        question = {
            "type": "choice",
            "name": "subtask_id",
            "instructions": instructions,
            "choices": [{"value": label, "description": menu[label]} for label in order],
        }
        payload = {"model": DECISION_MODEL, "input": [{"role": "user", "content": content}],
                   "questions": [question], "prompt_cache_options": {"mode": "explicit"}}
        # No cache breakpoints. Global Decisions charges input only, at double rate above 272K.
        long_rate = 200_000  # micro-USD per million input tokens
        bound = _cost(_DECISION_CONTEXT, 0, long_rate, 0)
        reservation = self._reserve(bound, "decision")
        body = self._post_json("https://api.openai.com" + DECISION_API, key, payload)
        if not isinstance(body, dict) or not re.fullmatch(
            r"gpt-6-luna(?:-\d{4}-\d{2}-\d{2})?", str(body.get("model", ""))
        ):
            raise BudgetError("Unconfirmed Decisions model; reservation retained")
        usage = body.get("usage")
        if not isinstance(usage, dict) or type(usage.get("input_tokens")) is not int:
            raise BudgetError("Unconfirmed Decisions usage; reservation retained")
        inputs = usage["input_tokens"]
        rate = long_rate if inputs > 272_000 else 100_000
        self.budget.settle(reservation, _cost(inputs, usage.get("output_tokens"), rate, 0), usage=usage)
        answers = body.get("answers")
        if not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], dict):
            raise ValueError("Expected exactly one decision answer")
        answer = answers[0]
        if answer.get("name") != "subtask_id" or answer.get("type") != "choice" or answer.get("choice") not in menu:
            raise ValueError("Decisions did not select a valid menu ID")
        return {"subtask_id": answer["choice"]}

    def _astra_count(self, key, payload, output_limit):
        # The counting API accepts the fields that render model input. Its public
        # pricing is free, including structured schemas and multimodal inputs.
        count_payload = {k: payload[k] for k in ("model", "input", "text", "reasoning")}
        for attempt in range(3):
            try:
                counted = self._post_json(self.endpoint + "/input_tokens", key, count_payload)
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                exc.close()
                if (status != 429 and not 500 <= status < 600) or attempt == 2:
                    raise AstraInputCountError(f"Astra input count returned HTTP {status}; no generation sent") from None
            except (OSError, http.client.HTTPException):
                if attempt == 2:
                    raise AstraInputCountError("Astra input count unavailable; no generation sent") from None
            except ValueError:
                raise AstraInputCountError("Invalid Astra input-count response; no generation sent") from None
            time.sleep(0.25 * (2 ** attempt))
        if not isinstance(counted, dict) or counted.get("object") != "response.input_tokens":
            raise AstraInputCountError("Astra input count was not confirmed; no generation sent")
        count = counted.get("input_tokens")
        if type(count) is not int or count < 1 or count + output_limit > _ASTRA_CONTEXT:
            raise AstraInputCountError("Invalid Astra input count or request exceeds its context")
        return count

    def _record_astra_usage(self, reservation, operation, body):
        # The API response may contain private frames, reasoning, text and headers.
        # Store only bounded identifiers and integer counters supplied in the response.
        receipt = {"reservation": reservation, "operation": operation}
        for name in ("model", "service_tier", "status"):
            value = body.get(name)
            receipt[name] = value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) else None
        usage = body.get("usage")
        for name in ("input_tokens", "output_tokens"):
            value = usage.get(name) if isinstance(usage, dict) else None
            receipt[name] = value if type(value) is int and value >= 0 else None
        write_json(self.root / "usage" / (reservation + ".json"), receipt)

    def _responses(self, operation, content, schema):
        if operation not in _OUTPUT_LIMITS:
            raise ValueError("Unknown Responses operation")
        endpoint = self.endpoint
        official = _is_official_endpoint(endpoint)
        key = self.api_key or os.environ.get("RSI_TEACHER_API_KEY")
        if not key and official:
            key = os.environ.get("OPENAI_API_KEY")
        if not self.model:
            raise RuntimeError("Set RSI_TEACHER_MODEL")
        if not key:
            setting = "RSI_TEACHER_API_KEY or OPENAI_API_KEY" if official else "RSI_TEACHER_API_KEY"
            raise RuntimeError(f"Set {setting} for the configured teacher endpoint")
        if self.budget is None:
            raise BudgetError("A shared, initialized RSI_TEACHER_BUDGET is required for paid requests")
        official_astra = official and self.model in ASTRA_MODELS
        output_limit = (_ASTRA_OUTPUT_LIMITS if self.model in ASTRA_MODELS else _OUTPUT_LIMITS)[operation]
        if (operation == "menu" and self.menu_contract == _V4_MENU_CONTRACT
                and any(p["type"] == "input_image" for p in content)):
            output_limit = 2048
        payload = {"model": self.model, "store": False, "max_output_tokens": output_limit, "input": [{"role": "user", "content": content}],
                   "text": {"format": {"type": "json_schema", "name": operation, "strict": True,
                                       "schema": schema}}}
        if official:
            payload["service_tier"] = "default"
            if self.model == BUDGET_MODEL:
                payload["reasoning"] = {"effort": "none"}
        if self.model in ASTRA_MODELS:
            if any("prompt_cache_breakpoint" in part for part in content):
                raise ValueError("Astra teacher content must have no cache write breakpoints")
            payload["reasoning"] = {"effort": "low"}
            # Explicit-only mode with zero breakpoints disables cache writes and reads.
            payload["prompt_cache_options"] = {"mode": "explicit"}
        if official_astra:
            count = self._astra_count(key, payload, output_limit)
            upper_bound = _astra_cost(min(count + 64, _ASTRA_CONTEXT), output_limit, self.model)
        else:
            context_limit, input_rate, output_rate = _billing_bounds(endpoint, self.model)
            upper_bound = _cost(context_limit, output_limit, input_rate, output_rate)
        # Only the free official input count precedes this atomic budget reservation.
        reservation = self._reserve(upper_bound, operation)
        body = self._post_json(endpoint, key, payload)
        if official_astra and isinstance(body, dict):
            try:
                self._record_astra_usage(reservation, operation, body)
            except OSError:
                # An auxiliary audit filesystem failure must not skip charging actual usage.
                logging.getLogger(__name__).warning("Could not persist Astra billing metadata for %s", reservation)
        if body.get("model") != self.model or (official and body.get("service_tier") != "default"):
            raise BudgetError("Unconfirmed response model or service tier; reservation retained")
        usage = body.get("usage") or {}
        input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        actual = (_astra_cost(input_tokens, output_tokens, self.model) if official_astra else
                  _cost(input_tokens, output_tokens, input_rate, output_rate))
        self.budget.settle(reservation, actual, usage=usage)
        if body.get("status") != "completed":
            raise ValueError("Incomplete teacher response")
        parts = [p for item in body.get("output", []) if item.get("type") == "message"
                 for p in item.get("content", [])]
        if not parts or any(p.get("type") != "output_text" for p in parts):
            raise ValueError("Teacher returned no structured output")
        return json.loads("".join(p["text"] for p in parts))

    def _menu_content(self, prompt, reference, *, audit=False):
        if reference is None:
            return [_text(prompt)]
        section = "menu_audit" if audit else "menu"
        instructions = self._prompts[section]["visual"] + "\n" + self._prompts["observation"]["layout"]
        return [_text(instructions + "\n" + prompt), reference["panel"]]

    def _audit_menu(self, main_command, subcommands, phase, *, missing=(), reference=None, guidance=None):
        schema = _object(
            complete={"type": "boolean"},
            reason={"type": "string"},
            checks=_array(_object(
                subtask_id=_choice(subcommands), preserved={"type": "boolean"}, reason={"type": "string"},
            )),
        )
        prompts = self._prompts["menu_audit"]
        prompt = prompts["base"].format(menu_contract=self.menu_contract) + "\n"
        if self.menu_contract == _V4_MENU_CONTRACT:
            prompt += prompts["v4"] + "\n"
        data = {"main": main_command, "subtasks": _menu_entries(subcommands)}
        if reference is not None:
            data.update(robot_state=reference["robot_state"], **guidance)
        if phase == "recheck":
            prompt += prompts["recheck"].format(review_protocol=self.review_protocol) + "\n"
            data["missing_subtask_ids"] = missing
        elif phase == "revision":
            prompt += prompts["revision"].format(review_protocol=self.review_protocol) + "\n"
        content = self._menu_content(prompt + json.dumps(data, ensure_ascii=False), reference, audit=True)
        return self.request("menu", content, schema)

    def _archived_menu_rejection(self, main_command):
        # 旧版可能留下多个候选。按内容摘要文件名排序并记录所用归档。
        for path in sorted((self.menu_dir / "rejected").glob("*.json")):
            previous = read_json(path)
            if (previous.get("main_command"), previous.get("model"), previous.get("contract")) != (
                main_command, self.model, self.menu_contract,
            ):
                continue
            menu = previous["menu"]
            subcommands = {identity: menu[identity] for identity in previous["subtask_order"]}
            if (menu.get("MAIN") != main_command or previous["version"] != digest(menu)
                    or set(subcommands) != set(menu) - {"MAIN"}):
                raise ValueError("旧版菜单审核归档与候选不匹配")
            return [{"phase": "initial", "candidate": {"subtasks": _menu_entries(subcommands)},
                     "audit": previous["audit"], "archive": path.name}]
        return []

    def _menu_review_attempt(self, main_command, schema, prompt, attempt, trace, path, *, missing=(), reference=None):
        if "candidate" not in attempt:
            attempt["candidate"] = self.request("menu", self._menu_content(prompt, reference), schema)
            write_json(path, trace)
        parse = _parse_visual_menu if reference is not None else _parse_menu
        menu = parse(main_command, attempt["candidate"])
        if reference is not None and "fixed_candidate" in trace:
            fixed = _parse_menu(main_command, trace["fixed_candidate"])
            if list(menu.items()) != list(fixed.items()):
                raise ValueError("生成完成判据时修改了指定子命令或顺序")
        is_v4 = self.menu_contract == _V4_MENU_CONTRACT
        if len(menu) > 255 or (not is_v4 and len(menu) < 2):
            raise ValueError("菜单须含一至 254 条可审核的子命令")
        subcommands = {k: v for k, v in menu.items() if k != "MAIN"}
        if is_v4 and not subcommands:
            attempt["audit"] = None
        if "audit" not in attempt:
            try:
                attempt["audit"] = self._audit_menu(main_command, subcommands, attempt["phase"], missing=missing,
                                                    reference=reference, guidance=getattr(menu, "guidance", None))
            except AstraInputCountError:
                raise
            except ValueError as error:
                # 中继只有确认请求已结算的无效输出才返回此类错误。
                attempt.update(audit=None, response_error=str(error))
        outcome, reason, missing = _audit_outcome(attempt["audit"], subcommands)
        if is_v4 and (error := _v4_menu_error(menu)):
            attempt["validation_error"] = error
            outcome, reason = "semantic_rejection", f"本地校验：{error}。{reason}"
        attempt.update(outcome=outcome, reason=reason, missing_subtask_ids=missing)
        write_json(path, trace)
        return menu

    def _build_reviewed_menu(self, main_command, schema, prompt, cache_path, *, fixed_candidate=None, reference=None):
        trace_path = self.menu_dir / "audits" / cache_path.name
        metadata = {"protocol": self.review_protocol, "main_command": main_command, "model": self.model}
        if reference is not None:
            metadata["reference_hash"] = reference["hash"]
        if trace_path.is_file():
            trace = read_json(trace_path)
            if any(trace.get(key) != value for key, value in metadata.items()):
                raise ValueError("菜单审核归档与本次任务不匹配")
            if fixed_candidate is not None and trace.get("fixed_candidate") != fixed_candidate:
                raise ValueError("现有审核归档与指定的子命令不符")
            fixed_candidate = trace.get("fixed_candidate")
            if trace["status"] == "approved":
                return trace["approved_menu"]
            if trace["status"] == "rejected" or not self._durable_requests:
                raise ValueError("已有未通过或中断的菜单审核，请检查归档")
        elif reference is not None:
            trace = {**metadata, "attempts": [{"phase": "initial"}]}
            if fixed_candidate is not None:
                trace["fixed_candidate"] = fixed_candidate
        elif fixed_candidate is not None:
            trace = {**metadata, "attempts": [{"phase": "initial", "candidate": fixed_candidate}],
                     "fixed_candidate": fixed_candidate}
        else:
            attempts = self._archived_menu_rejection(main_command) or [{"phase": "initial"}]
            trace = {**metadata, "attempts": attempts}
        trace["status"] = "in_progress"
        write_json(trace_path, trace)
        try:
            attempts = trace["attempts"]
            first = attempts[0]
            menu = self._menu_review_attempt(main_command, schema, prompt, first, trace, trace_path, reference=reference)
            last = first
            if first["outcome"] != "approved":
                if fixed_candidate is not None and first["outcome"] != "incomplete":
                    raise ValueError(f"指定的子命令未通过语义审核：{first['reason']}")
                if len(attempts) == 1:
                    if first["outcome"] == "incomplete":
                        attempts.append({"phase": "recheck", "candidate": first["candidate"]})
                    else:
                        attempts.append({"phase": "revision"})
                    write_json(trace_path, trace)
                last = attempts[1]
                feedback = {"main": main_command, "candidate": first["candidate"], "audit": first["audit"]}
                if reference is not None:
                    feedback["robot_state"] = reference["robot_state"]
                if first["missing_subtask_ids"]:
                    feedback["missing_subtask_ids"] = first["missing_subtask_ids"]
                if "validation_error" in first:
                    feedback["本地校验"] = first["validation_error"]
                prompts = self._prompts["menu"]
                revision_prompt = prompts["revise"].format(review_protocol=self.review_protocol) + "\n"
                if self.menu_contract == _V4_MENU_CONTRACT:
                    revision_prompt += prompts["v4_decomposition"] + "\n"
                revision_prompt += json.dumps(feedback, ensure_ascii=False, sort_keys=True)
                menu = self._menu_review_attempt(
                    main_command, schema, revision_prompt, last, trace, trace_path,
                    missing=first["missing_subtask_ids"], reference=reference,
                )
            if last["outcome"] != "approved":
                raise ValueError("菜单在一次修订或补审后仍未通过语义审核")
        except (OSError, RuntimeError, AstraInputCountError) as error:
            trace.update(status="blocked", failure=type(error).__name__, failure_reason=str(error))
            write_json(trace_path, trace)
            raise
        except (TypeError, ValueError) as error:
            trace.update(status="rejected", failure=type(error).__name__, failure_reason=str(error))
            write_json(trace_path, trace)
            raise
        record = {"main_command": main_command, "menu": menu, "model": self.model, "version": digest(menu),
                  "contract": self.menu_contract, "subtask_order": [k for k in menu if k != "MAIN"],
                  "audit": last["audit"]}
        if reference is not None:
            record.update(guidance=menu.guidance, reference_hash=reference["hash"],
                          visual_version=digest([menu.version, reference["hash"]]))
        trace.update(status="approved", approved_menu=record)
        write_json(trace_path, trace)
        return record

    def build_menu(self, main_command, observation=None, *, fixed_candidate=None):
        """有参考观测时，在生成和审核阶段共同核对双视角与完成判据。"""
        if not isinstance(main_command, str) or not main_command.strip():
            raise ValueError("The main command must be nonempty text")
        reviewed = self.reviewed_menu
        contract = self.menu_contract
        expected = None
        if fixed_candidate is not None:
            if contract != _V4_MENU_CONTRACT:
                raise ValueError("指定子命令需要使用第四版菜单协议")
            expected = _parse_menu(main_command, fixed_candidate)
            if error := _v4_menu_error(expected):
                raise ValueError(f"指定子命令无效：{error}")
        reference = None
        if observation is not None:
            if contract != _V4_MENU_CONTRACT or observation.get("prompt", main_command) != main_command:
                raise ValueError("视觉拆分需要当前任务的第四版初始观测")
            reference = dict(panel=_panel(observation), robot_state=_robot_state(observation))
            reference["hash"] = digest([reference, self._prompts["observation"], self._prompts["menu"],
                                       self._prompts["menu_audit"]])
        key_contract = _VISUAL_MENU_CONTRACT if reference is not None else contract
        key = digest([key_contract, self.model, main_command]) if reviewed else digest(main_command)
        path = self.menu_dir / (key + ".json")
        with locked(path.with_suffix(".lock")):
            if path.exists():
                record = read_json(path)
                menu = _frozen_menu(record, main_command, self.model if reviewed else None, contract=contract)
                if reference is not None and (not isinstance(menu, VisualMenu) or record.get("reference_hash") != reference["hash"]):
                    raise ValueError("已保存的视觉菜单与参考观测或提示词不符，请使用独立目录")
                if expected is not None and list(menu.items()) != list(expected.items()):
                    raise ValueError("本次已保存的菜单与指定的子命令不符")
                return menu
            schema = _object(subtasks=_array(_object(subtask_id={"type": "string"}, instruction={"type": "string"})))
            prompts = self._prompts["menu"]
            if reviewed:
                prompt = prompts["reviewed"].format(menu_contract=contract) + "\n"
                if contract == _V4_MENU_CONTRACT:
                    prompt += prompts["v4_decomposition"] + "\n"
                data = {"main": main_command}
                if reference is not None:
                    text = {"type": "string"}
                    schema = _object(task_description=text, observation_guide=text,
                                     subtasks=_array(_object(subtask_id=text, instruction=text,
                                                             completion_condition=text)))
                    data["robot_state"] = reference["robot_state"]
                    if fixed_candidate is not None:
                        data["fixed_candidate"] = fixed_candidate
                prompt += json.dumps(data, ensure_ascii=False)
                record = self._build_reviewed_menu(main_command, schema, prompt, path, fixed_candidate=fixed_candidate,
                                                   reference=reference)
                menu = _frozen_menu(record, main_command, self.model, contract=contract)
            else:
                prompt = prompts["legacy"] + "\n" + main_command
                menu = _parse_menu(main_command, self.request("menu", [_text(prompt)], schema))
                record = {"main_command": main_command, "menu": menu, "model": self.model, "version": digest(menu)}
            write_json(path, record)
            return menu

    def guide(self, observation, main_command, *, episode_id, step, history):
        """按当前观测生成一条动作指令。相同局、控制步与输入复用平台代理的请求回执。"""
        if not isinstance(main_command, str) or not main_command.strip() or type(step) is not int or step < 0:
            raise ValueError("需要主命令和非负控制步")
        timeline = []
        frames = []
        previous = -1
        for i, item in enumerate(history):
            when, instruction = item["step"], item["instruction"]
            if (type(when) is not int or not previous < when < step or (i == 0 and when != 0)
                    or not isinstance(instruction, str) or not instruction.strip()):
                raise ValueError("指令历史须从第 0 步开始，按时间严格递增且早于当前观测")
            timeline.append({"step": when, "instruction": instruction})
            # 保留初始对象身份和最近两次动作前的画面，短历史中同一帧只传一次。
            if i == 0 or i >= len(history) - 2:
                frames.append((when, item["observation"]))
            previous = when
        if step and not timeline:
            raise ValueError("非首块请求缺少此前的指令历史")
        context = {"main": main_command, "episode_id": episode_id, "step": step, "history": timeline}
        content = [_text(self._prompts["guide"]["instructions"]), _text(json.dumps(context, ensure_ascii=False))]
        frames.append((step, observation))
        for when, obs in frames:
            content.extend([_text(json.dumps({"step": when, "robot_state": _robot_state(obs)})), _panel(obs)])
        schema = _object(instruction={"type": "string"})
        result = self.request("guide", content, schema)
        try:
            return _libero_guide_instruction(result)
        except ValueError as error:
            # 仅对已收到的无效指令纠正一次，原样重发会命中同一份缓存回执。
            revised = [*content, _text(f'{error}。{self._prompts["guide"]["correct"]}')]
            return _libero_guide_instruction(self.request("guide", revised, schema))

    def _decision_instructions(self, context):
        prompts = self._prompts["decision"]
        if "completion_conditions" not in context:
            return prompts["subtasks_only"]
        instructions = self._prompts["observation"]["layout"] + "\n" + prompts["visual"]
        if "example_id" in context:
            instructions += "\n" + prompts["examples"].format(tag=context["example_id"])
        for previous, following in pairwise(context["subtasks"]):
            if previous["subtask_id"] == context["previous_id"]:
                instructions += "\n" + prompts["transition"].format(
                    condition=context["completion_conditions"][context["previous_id"]],
                    previous_id=previous["subtask_id"], previous_instruction=previous["instruction"],
                    next_id=following["subtask_id"], next_instruction=following["instruction"],
                )
                break
        return instructions

    def decision(self, observation, main_command, previous_id, menu, *, episode_id, step, subtasks_only=False,
                 examples=None):
        visual = isinstance(menu, VisualMenu)
        if visual:
            menu.validate()
            subtasks_only = True
            if step == 0 and previous_id == "MAIN":
                previous_id = None
        choices = {k: v for k, v in menu.items() if k != "MAIN"} if subtasks_only else menu
        if subtasks_only and not 2 <= len(choices) <= 255:
            raise ValueError("仅子任务模式要求 2 至 255 个子命令")
        if menu.get("MAIN") != main_command or (previous_id not in choices and not (
                subtasks_only and step == 0 and previous_id is None)):
            raise ValueError("Decision and menu belong to different tasks")
        context = {"main": main_command, "previous_id": previous_id,
                   "step": step, "robot_state": _robot_state(observation)}
        image = _panel(observation)
        identity = [DECISION_API, DECISION_MODEL, episode_id, step, digest(menu)]
        if visual:
            context.update(subtasks=_menu_entries(choices), previous_instruction=choices.get(previous_id),
                           **menu.guidance)
            identity.append(menu.version)
        references = []
        if examples is not None:
            tag = previous_id or next(iter(choices))
            references = examples.content(menu, tag)
            context["example_id"] = tag
            identity.append(digest(references))
        if subtasks_only:
            version = digest(self._decision_instructions(context))
            context.update(episode_id=episode_id, subtasks_only=version)
            identity.append(version)
        key = digest(identity)
        signature = digest([context, hashlib.sha256(image["image_url"].encode("ascii")).hexdigest()])
        path = self.root / "decisions" / (key + ".json")
        with locked(path.with_suffix(".lock")):
            if path.exists():
                record = read_json(path)
                if record["input_hash"] != signature:
                    raise ValueError("Conflicting replay of an existing decision")
                if subtasks_only and (record["failure"] or record["local_only"] or record["id"] not in choices):
                    raise ValueError("已有回执不是有效的子任务选令")
                return record["id"]
            local_only = len(choices) == 1 or len(choices) > 255
            chosen, failure = "MAIN", None
            if len(choices) > 255:
                failure = "TooManyChoices"
            elif not local_only:
                try:
                    content = [_text(json.dumps(context, ensure_ascii=False)), *references, image]
                    result = self.request("decision", content, choices)
                    if not isinstance(result, dict) or set(result) != {"subtask_id"} or result["subtask_id"] not in choices:
                        raise ValueError("Invalid decision")
                    chosen = result["subtask_id"]
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    if subtasks_only or (self.v3_horizon is not None and isinstance(exc, (OSError, RuntimeError))):
                        raise
                    failure = type(exc).__name__
            write_json(path, {"episode": episode_id, "step": step, "menu_version": digest(menu),
                              "input_hash": signature, "id": chosen, "failure": failure,
                              "api": DECISION_API, "model": None if local_only else DECISION_MODEL,
                              "local_only": local_only})
            return chosen

    def annotate(self, numbered_frames, main_command, menu):
        if menu.get("MAIN") != main_command:
            raise ValueError("Annotation and menu belong to different tasks")
        subcommands = {k: v for k, v in menu.items() if k != "MAIN"}
        if not subcommands:
            return {"events": []}
        horizon = self.v3_horizon
        prompts = self._prompts["annotation"]
        prompt = prompts["base"]
        if horizon is not None:
            prompt += prompts["contiguous"].format(
                annotation_contract=_V3_ANNOTATION_CONTRACT, horizon=horizon,
            )
        content = [_text(prompt + "\n" + json.dumps({"main": main_command, "subtasks": subcommands},
                                                    ensure_ascii=False))]
        frame_steps = {}
        previous_step = -1
        for frame_id, step, observation in numbered_frames:
            if horizon is not None and (
                type(frame_id) is not int or type(step) is not int or frame_id != len(frame_steps)
                or step <= previous_step or (frame_id == 0 and step != 0)
            ):
                raise ValueError("第三版重标注须提供从第 0 帧开始的连续帧号与严格递增的控制步")
            previous_step = step
            frame_steps[frame_id] = step
            content.extend([_text(f"frame_id={frame_id}, control_step={step}"), _panel(observation)])
        fields = {"subtask_id": _choice(subcommands), "start_frame": {"type": "integer"},
                  "evidence_frame": {"type": "integer"}}
        if horizon is not None:
            if previous_step < horizon:
                return {"events": []}
            fields["evidence"] = {"type": "string"}
        event_schema = _object(**fields)
        result = self.request("annotate", content, _object(events=_array(event_schema)))
        if not isinstance(result, dict) or set(result) != {"events"} or not isinstance(result["events"], list):
            raise ValueError("Invalid annotation")
        intervals = {}
        for event in result["events"]:
            if not isinstance(event, dict) or set(event) != set(event_schema["properties"]):
                raise ValueError("Invalid annotation event fields")
            subtask, start, end = event["subtask_id"], event["start_frame"], event["evidence_frame"]
            if (not isinstance(subtask, str) or subtask not in subcommands
                    or type(start) is not int or type(end) is not int
                    or start not in frame_steps or end not in frame_steps or start >= end):
                raise ValueError("Unknown subtask or invalid frame reference")
            if horizon is not None:
                if (frame_steps[end] - frame_steps[start] < horizon
                        or not isinstance(event["evidence"], str) or not event["evidence"].strip()):
                    raise ValueError("第三版重标注需要完整窗口长度和可见的连续成功证据")
                intervals.setdefault(subtask, []).append((start, end))
        for spans in intervals.values():
            spans.sort()
            if any(end > next_start for (_, end), (next_start, _) in pairwise(spans)):
                raise ValueError("同一子命令的重标注区间不能重叠")
        return result
