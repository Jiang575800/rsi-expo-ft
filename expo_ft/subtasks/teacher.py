"""Fixed task menus, causal rollout decisions and whole-episode visual annotations."""

import base64
import hashlib
import http.client
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

import numpy as np

from ._storage import digest, locked, read_json, write_json
from .budget import Budget, BudgetError


_OPENAI_RESPONSES = "https://api.openai.com/v1/responses"
DECISION_API = "/v1/decisions"
DECISION_MODEL = "gpt-6-luna"
_DECISION_CONTEXT = 1_050_000
BUDGET_MODEL = "gpt-5.4-mini-2026-03-17"
ASTRA_MODEL = "gpt-6-astra"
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


def _astra_cost(input_count, output_count):
    # 官方 Standard 美元/百万 token。长上下文价格适用于整笔请求。
    if type(input_count) is not int or input_count < 0:
        raise BudgetError("Invalid Astra input token count")
    rates = (20_000_000, 75_000_000) if input_count > 272_000 else (10_000_000, 50_000_000)
    return _cost(input_count, output_count, *rates)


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

    def __init__(self, root, *, model=None, endpoint=None, api_key=None, request=None, menu_dir=None):
        self.root = Path(root) / "teacher"
        # Separate experiment arms may share the frozen task menus while keeping
        # their per-episode decisions, snapshots and failure receipts independent.
        self.menu_dir = Path(menu_dir or os.environ.get("RSI_TEACHER_MENU_DIR") or self.root / "menus")
        self.model = model or os.environ.get("RSI_TEACHER_MODEL") or BUDGET_MODEL
        self.endpoint = endpoint or os.environ.get("RSI_TEACHER_ENDPOINT", _OPENAI_RESPONSES)
        _is_official_endpoint(self.endpoint)
        self._opener = urllib.request.build_opener(_NoRedirect())
        self.api_key = api_key
        self.budget = None
        self.request = request or self.request_api
        if request is None:
            if os.environ.get("RSI_TEACHER_QUEUE"):
                from .relay import queue_request
                self.request = queue_request
            elif os.environ.get("RSI_TEACHER_BUDGET"):
                self.budget = Budget(os.environ["RSI_TEACHER_BUDGET"])

    def _post_json(self, endpoint, key, payload):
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
        payload = {"model": DECISION_MODEL, "input": [{"role": "user", "content": content}],
                   "questions": [question], "prompt_cache_options": {"mode": "explicit"}}
        # No cache breakpoints. Global Decisions charges input only, at double rate above 272K.
        long_rate = 200_000  # micro-USD per million input tokens
        bound = _cost(_DECISION_CONTEXT, 0, long_rate, 0)
        reservation = self.budget.reserve(bound, operation="decision")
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
        official_astra = official and self.model == ASTRA_MODEL
        output_limit = (_ASTRA_OUTPUT_LIMITS if self.model == ASTRA_MODEL else _OUTPUT_LIMITS)[operation]
        payload = {"model": self.model, "store": False, "max_output_tokens": output_limit, "input": [{"role": "user", "content": content}],
                   "text": {"format": {"type": "json_schema", "name": operation, "strict": True,
                                       "schema": schema}}}
        if official:
            payload["service_tier"] = "default"
            if self.model == BUDGET_MODEL:
                payload["reasoning"] = {"effort": "none"}
        if self.model == ASTRA_MODEL:
            if any("prompt_cache_breakpoint" in part for part in content):
                raise ValueError("Astra teacher content must have no cache write breakpoints")
            payload["reasoning"] = {"effort": "low"}
            # Explicit-only mode with zero breakpoints disables cache writes and reads.
            payload["prompt_cache_options"] = {"mode": "explicit"}
        if official_astra:
            count = self._astra_count(key, payload, output_limit)
            upper_bound = _astra_cost(min(count + 64, _ASTRA_CONTEXT), output_limit)
        else:
            context_limit, input_rate, output_rate = _billing_bounds(endpoint, self.model)
            upper_bound = _cost(context_limit, output_limit, input_rate, output_rate)
        # Only the free official input count precedes this atomic budget reservation.
        reservation = self.budget.reserve(upper_bound, operation=operation)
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
        actual = (_astra_cost(input_tokens, output_tokens) if official_astra else
                  _cost(input_tokens, output_tokens, input_rate, output_rate))
        self.budget.settle(reservation, actual, usage=usage)
        if body.get("status") != "completed":
            raise ValueError("Incomplete teacher response")
        parts = [p for item in body.get("output", []) if item.get("type") == "message"
                 for p in item.get("content", [])]
        if not parts or any(p.get("type") != "output_text" for p in parts):
            raise ValueError("Teacher returned no structured output")
        return json.loads("".join(p["text"] for p in parts))

    def build_menu(self, main_command):
        if not isinstance(main_command, str) or not main_command.strip():
            raise ValueError("The main command must be nonempty text")
        key = digest(main_command)
        path = self.menu_dir / (key + ".json")
        with locked(path.with_suffix(".lock")):
            if path.exists():
                saved = read_json(path)
                menu = saved["menu"]
                if saved.get("version") != digest(menu) or menu.get("MAIN") != main_command:
                    raise ValueError("Cached task menu differs from its frozen version")
                return menu
            schema = _object(subtasks=_array(_object(subtask_id={"type": "string"}, instruction={"type": "string"})))
            prompt = ("从下列机器人主任务的文字中拆出可执行且能从画面看出完成的子任务。"
                      "每项指定一个简短大写 ASCII 标识（用下划线分词）和一条可以直接交给机器人的英文指令。"
                      "保留目标对象与位置。不要返回 MAIN。主命令：\n" + main_command)
            answer = self.request("menu", [_text(prompt)], schema)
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
            write_json(path, {"main_command": main_command, "menu": menu, "model": self.model,
                              "version": digest(menu)})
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
        prompt = ("下面是同一个完整回合的顺序画面，左为固定相机，右为腕部相机。"
                  "只列你判断在本回合实际完成的菜单子任务，可列多次或留空。"
                  "start_frame 是这次有效操作开始时的帧号，evidence_frame 是首次看见该次完成的帧号。"
                  "返回帧号，不返回控制步或时间。\n"
                  + json.dumps({"main": main_command, "subtasks": subcommands}, ensure_ascii=False))
        content = [_text(prompt)]
        frame_ids = set()
        for frame_id, step, observation in numbered_frames:
            frame_ids.add(frame_id)
            content.extend([_text(f"frame_id={frame_id}, control_step={step}"), _panel(observation)])
        event_schema = _object(subtask_id=_choice(subcommands), start_frame={"type": "integer"},
                               evidence_frame={"type": "integer"})
        result = self.request("annotate", content, _object(events=_array(event_schema)))
        if not isinstance(result, dict) or set(result) != {"events"} or not isinstance(result["events"], list):
            raise ValueError("Invalid annotation")
        for event in result["events"]:
            if not isinstance(event, dict) or set(event) != set(event_schema["properties"]):
                raise ValueError("Invalid annotation event fields")
            start, evidence = event["start_frame"], event["evidence_frame"]
            if (event["subtask_id"] not in subcommands or type(start) is not int or type(evidence) is not int
                    or start not in frame_ids or evidence not in frame_ids or not start < evidence):
                raise ValueError("Unknown subtask or invalid frame reference")
        return result
