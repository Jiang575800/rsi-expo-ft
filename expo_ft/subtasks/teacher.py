"""Fixed task menus, causal rollout decisions and whole-episode visual annotations."""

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
_V4_DECOMPOSITION = (
    "为回合内教师规划至少两个依次可选、可执行且结束状态可见的不同动作阶段。"
    "按机器人会实际执行的顺序列出；至少有一个完成后主任务仍未完成的中间状态。"
    "每条 instruction 会原样传给 π₀.₅。采用 LIBERO 风格的短英文祈使句，"
    "每句表达一个动作，优先用 move、pick up、put、push、open、close 等常用动词。"
    "保留原任务区分物体和位置所需的词，避免代词，能沿用主命令的词就沿用。"
    "阶段的起始条件和详细视觉判据留给审核说明；指令中仅保留必要的对象、地点或简短目标状态。"
    "最后一步可以实现主任务结果，但需要说清机器人接下来要做的具体动作。"
    "例如主命令 close the top drawer of the cabinet，候选可写 "
    "move the gripper in front of the top drawer of the cabinet，"
    "接着写 push the top drawer of the cabinet closed。"
    "禁止复述主命令及其同义改写、重复同一动作或为凑数添加等待、复位、撤手等动作。"
    "不要编造场景物件、夹爪能力、距离、角度或仿真阈值。如果无法给出有证据可判的不同阶段，返回空列表。"
)
_V3_ANNOTATION_CONTRACT = "rsi-v3-contiguous-segment-1"
_OUTPUT_LIMITS = {"menu": 512, "annotate": 768}
_ASTRA_OUTPUT_LIMITS = {"menu": 1024, "annotate": 1536}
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


def _v4_menu_error(menu):
    subcommands = [command for key, command in menu.items() if key != "MAIN"]
    if len(subcommands) < 2:
        return "至少需要两条不同动作阶段的子命令"
    normalized = [tuple(re.findall(r"[^\W_]+", text.casefold())) for text in subcommands]
    main = tuple(re.findall(r"[^\W_]+", menu["MAIN"].casefold()))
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
            return {"MAIN": main_command, **{key: subcommands[key] for key in order}}
    return menu


def v4_menu_review(run_dir, main_command):
    """Read the validated menu and construct what the operator will approve."""
    key = digest([_V4_MENU_CONTRACT, ASTRA_62_MODEL, main_command])
    record = read_json(run_dir / "menus" / (key + ".json"))
    menu = _frozen_menu(record, main_command, ASTRA_62_MODEL, contract=_V4_MENU_CONTRACT)
    review = {
        "run_dir": str(run_dir.resolve()),
        "contract": _V4_MENU_CONTRACT,
        "model": ASTRA_62_MODEL,
        "main_command": main_command,
        "subtasks": _menu_entries({key: value for key, value in menu.items() if key != "MAIN"}),
        "audit": record["audit"],
    }
    return dict(review, approval=digest(review))


def require_v4_menu_approval(run_dir, main_command, approval):
    path = run_dir / "menu-review.json"
    if not approval or not path.is_file():
        raise ValueError("双开需要先预览并确认主命令与子命令")
    review = v4_menu_review(run_dir, main_command)
    if approval != review["approval"] or read_json(path) != review:
        raise ValueError("确认摘要与本次预览菜单不符，请核对后再启动双开")
    return _parse_menu(main_command, {"subtasks": review["subtasks"]})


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


class Teacher:
    """Pass request(operation, content, schema) for deterministic local testing."""

    def __init__(self, root, *, model=None, endpoint=None, api_key=None, request=None, menu_dir=None, v3_horizon=None,
                 transport=None, v4_menu=False):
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
        """The wire format carries a choice menu for decision and an output schema for menu/annotate."""
        if operation == "decision":
            return self._decisions(content, schema)
        return self._responses(operation, content, schema)

    def _decisions(self, content, menu):
        """Ask one fixed-menu choice question using the current text and camera evidence."""
        if not isinstance(menu, dict) or "MAIN" not in menu or not 2 <= len(menu) <= 255:
            raise ValueError("Decisions requires a menu of 2 to 255 choices including MAIN")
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
        question = {
            "type": "choice",
            "name": "subtask_id",
            "instructions": "根据本体状态和当前双视角，选机器人接下来应该执行的指令。"
                            "左图是固定相机，右图是腕部相机。要继续完整主任务时选 MAIN。",
            "choices": [{"value": label, "description": menu[label]} for label in sorted(menu)],
        }
        if self.menu_contract == _V4_MENU_CONTRACT:
            question["instructions"] += (
                "用当前画面判断哪个阶段的前置状态已成立且结束状态尚未达到。"
                "正在有效推进且尚未完成的阶段可以继续，当前已满足结束条件的阶段不要重复。"
                "遇到证据不足或菜单阶段都不适用时选 MAIN。"
            )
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
            raise ValueError("Responses handles menu and annotate operations")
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

    def _audit_menu(self, main_command, subcommands, phase, *, missing=()):
        schema = _object(
            complete={"type": "boolean"},
            reason={"type": "string"},
            checks=_array(_object(
                subtask_id=_choice(subcommands), preserved={"type": "boolean"}, reason={"type": "string"},
            )),
        )
        prompt = (
            f"协议 {self.menu_contract}。你独立审核下列机器人主命令与候选子命令组。"
            "先从主命令提取各物体的身份、属性、初始方位、数量，以及目标位置、空间关系、"
            "先后依赖和应达成的结果。逐一检查每条子命令是否独立保留与其阶段相关的约束，"
            "是否引入对象替换、新要求、方位反转、歧义或主任务没有要求的动作。"
            "判断执行该子命令时选中其他同类对象是否也说得通，以及对象移动后还能否沿用初始身份。"
            "再核对整组是否覆盖全部必要动作、对象和关系，含只能由全组表达的约束。"
            "每个候选 ID 恰好返回一项，reason 写出保留或丢失的条件。"
            "若发现丢失、歧义或无法判断，标记该项 preserved=false 或整组 complete=false。"
            "组级 reason 简述已核对的条件或缺陷。只审核，不改写。\n"
        )
        if self.menu_contract == _V4_MENU_CONTRACT:
            prompt += (
                "核对子命令是否是 LIBERO 风格的单条英文短动作句。若包含不必要的专业术语、"
                "执行条件从句、测量判据或多个动作，判该项 preserved=false，并说明需要简化之处。"
                "动作句可保留必要的目标状态，如 closed。逐项在 reason 中写出阶段所需的起始状态及可见终点。"
                "列出至少一个已完成子命令而主任务仍未完成的中间状态。逐项反问该条是否只是主命令的同义改写，"
                "是否重复别条动作，或把阶段起点移回整个任务开头。最后一项可达到主任务终点，但须从已明确的前置状态完成剩余动作。"
                "若少于两条、无可见中间状态、整组凑数，或任一项是复述、不可执行或虚构的动作，判 complete=false，"
                "并把对应条目标为 preserved=false。不得只因保留原任务语义就通过。\n"
            )
        data = {"main": main_command, "subtasks": _menu_entries(subcommands)}
        if phase == "recheck":
            prompt += (
                f"协议 {self.review_protocol}。上一次审核回执结构不完整。候选子命令保持原样。"
                "重新独立审核完整候选，列出每个子命令的检查结果，特别核对上次缺少有效意见的编号。\n"
            )
            data["missing_subtask_ids"] = missing
        elif phase == "revision":
            prompt += f"协议 {self.review_protocol}。独立审查修订后的完整候选和原始主命令。\n"
        return self.request("menu", [_text(prompt + json.dumps(data, ensure_ascii=False))], schema)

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

    def _menu_review_attempt(self, main_command, schema, prompt, attempt, trace, path, *, missing=()):
        if "candidate" not in attempt:
            attempt["candidate"] = self.request("menu", [_text(prompt)], schema)
            write_json(path, trace)
        menu = _parse_menu(main_command, attempt["candidate"])
        is_v4 = self.menu_contract == _V4_MENU_CONTRACT
        if len(menu) > 255 or (not is_v4 and len(menu) < 2):
            raise ValueError("菜单须含一至 254 条可审核的子命令")
        subcommands = {k: v for k, v in menu.items() if k != "MAIN"}
        if is_v4 and not subcommands:
            attempt["audit"] = None
        if "audit" not in attempt:
            try:
                attempt["audit"] = self._audit_menu(main_command, subcommands, attempt["phase"], missing=missing)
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

    def _build_reviewed_menu(self, main_command, schema, prompt, cache_path, *, fixed_candidate=None):
        trace_path = self.menu_dir / "audits" / cache_path.name
        metadata = {"protocol": self.review_protocol, "main_command": main_command, "model": self.model}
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
            menu = self._menu_review_attempt(main_command, schema, prompt, first, trace, trace_path)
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
                if first["missing_subtask_ids"]:
                    feedback["missing_subtask_ids"] = first["missing_subtask_ids"]
                if "validation_error" in first:
                    feedback["本地校验"] = first["validation_error"]
                revision_prompt = (
                    f"协议 {self.review_protocol}。根据独立语义审核指出的问题，修订下面的全部子命令。"
                    "以原始主命令为准，补回丢失的条件、消除歧义，并保留原有正确约束。"
                    "输出完整修订菜单，使用英文指令和大写 ASCII 编号。\n"
                )
                if self.menu_contract == _V4_MENU_CONTRACT:
                    revision_prompt += _V4_DECOMPOSITION + "\n"
                revision_prompt += json.dumps(feedback, ensure_ascii=False, sort_keys=True)
                menu = self._menu_review_attempt(
                    main_command, schema, revision_prompt, last, trace, trace_path,
                    missing=first["missing_subtask_ids"],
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
        trace.update(status="approved", approved_menu=record)
        write_json(trace_path, trace)
        return record

    def build_menu(self, main_command, *, fixed_candidate=None):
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
        key = digest([contract, self.model, main_command]) if reviewed else digest(main_command)
        path = self.menu_dir / (key + ".json")
        with locked(path.with_suffix(".lock")):
            if path.exists():
                menu = _frozen_menu(read_json(path), main_command, self.model if reviewed else None, contract=contract)
                if expected is not None and list(menu.items()) != list(expected.items()):
                    raise ValueError("本次已保存的菜单与指定的子命令不符")
                return menu
            schema = _object(subtasks=_array(_object(subtask_id={"type": "string"}, instruction={"type": "string"})))
            prompt = ("从下列机器人主任务的文字中拆出可执行且能从画面看出完成的子任务。"
                      "每项指定一个简短大写 ASCII 标识（用下划线分词）和一条可以直接交给机器人的英文指令。"
                      "保留目标对象与位置。不要返回 MAIN。主命令：\n" + main_command)
            if reviewed:
                prompt = (
                    f"协议 {contract}。把机器人的主命令拆成可单独执行、可从画面判断完成的英文祈使句。"
                    "每条指令都能单独指明目标。保留该阶段所需的对象名称、属性、数量、初始方位、目标位置、"
                    "空间关系、顺序与约束。对象移动后仍用初始身份，展开代词。"
                    "同类对象可因颜色、位置、大小或其他条件而有别。若换一个对象也符合子命令，"
                    "检查并补回主命令提供的辨认条件。保留原有否定和条件，遵循必要顺序，"
                    "并让整组覆盖完整任务。用大写 ASCII 标识，用下划线分词。不要返回 MAIN。\n"
                )
                if contract == _V4_MENU_CONTRACT:
                    prompt += _V4_DECOMPOSITION + "\n"
                prompt += json.dumps({"main": main_command}, ensure_ascii=False)
                record = self._build_reviewed_menu(main_command, schema, prompt, path, fixed_candidate=fixed_candidate)
                menu = _frozen_menu(record, main_command, self.model, contract=contract)
            else:
                menu = _parse_menu(main_command, self.request("menu", [_text(prompt)], schema))
                record = {"main_command": main_command, "menu": menu, "model": self.model, "version": digest(menu)}
            write_json(path, record)
            return menu

    def decision(self, observation, main_command, previous_id, menu, *, episode_id, step):
        if menu.get("MAIN") != main_command or previous_id not in menu:
            raise ValueError("Decision and menu belong to different tasks")
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite 8-dimensional LIBERO state")
        context = {"main": main_command, "previous_id": previous_id,
                   "step": step, "robot_state": state.tolist()}
        image = _panel(observation)
        key = digest([DECISION_API, DECISION_MODEL, episode_id, step, digest(menu)])
        signature = digest([context, hashlib.sha256(image["image_url"].encode("ascii")).hexdigest()])
        path = self.root / "decisions" / (key + ".json")
        with locked(path.with_suffix(".lock")):
            if path.exists():
                record = read_json(path)
                if record["input_hash"] != signature:
                    raise ValueError("Conflicting replay of an existing decision")
                return record["id"]
            local_only = len(menu) == 1 or len(menu) > 255
            chosen, failure = "MAIN", None
            if len(menu) > 255:
                failure = "TooManyChoices"
            elif not local_only:
                try:
                    result = self.request("decision", [_text(json.dumps(context, ensure_ascii=False)), image], menu)
                    if not isinstance(result, dict) or set(result) != {"subtask_id"} or result["subtask_id"] not in menu:
                        raise ValueError("Invalid decision")
                    chosen = result["subtask_id"]
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    if self.v3_horizon is not None and isinstance(exc, (OSError, RuntimeError)):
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
        prompt = ("下面是同一个完整回合的顺序画面，左为固定相机，右为腕部相机。"
                  "只列你判断在本回合实际完成的菜单子任务，可列多次或留空。"
                  "start_frame 是这次有效操作开始时的帧号，evidence_frame 是首次看见该次完成的帧号。"
                  "返回帧号，不返回控制步或时间。")
        if horizon is not None:
            prompt += (
                f"协议 {_V3_ANNOTATION_CONTRACT}。从 start_frame 对应的观测开始，"
                "到 evidence_frame 对应的观测为止，整段应当是针对同一子命令、同一目标的连续成功尝试。"
                "起点选在这次有效动作开始之前，证据选首次清楚达到该子命令完成状态的帧。"
                "逐个核对两端之间的画面，确认动作从起点可执行、始终推进同一个目标，"
                "剔除先前失败、重试、反转、换对象、明显等待和无关动作。"
                "结合首帧与两个视角追踪对象初始身份，主命令的方位不一定等于画面横向的左右。"
                f"两端之间须有至少 {horizon} 个可切分的连续控制步，"
                "不足时省略该段，切勿把起点提前凑长度。用 evidence 简述目标身份的跨帧依据、连续动作和完成状态。"
                "看不清对象身份、连续性或完成状态时省略。完整主任务未成功时，仍可保留可确认完成的子任务。"
                "同一子命令可以有多个独立完成的区间，各区间互不重叠。"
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
