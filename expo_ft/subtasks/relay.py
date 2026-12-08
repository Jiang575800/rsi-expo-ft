"""本轮 GPU 文件队列与本机持久回执。请求只包含教师输入。"""
import gzip
import io
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

from ._storage import digest, locked, read_json, write_json
from .budget import BudgetError, BudgetExceeded
from .platform_proxy import BeforeSubmission
from .teacher import (
    ASTRA_MODELS,
    BUDGET_MODEL,
    DECISION_API,
    DECISION_MODEL,
    AstraInputCountError,
)

QUEUE = Path("/trisol/output/rsi-joint-expo-1127/teacher-queue")
MAX_BYTES = 96 * 1024**2
TTL = 1200
HEARTBEAT_MAX_AGE = 45
HEARTBEAT_GRACE = 5
OPERATIONS = {"menu", "decision", "annotate", "guide"}
MODEL = BUDGET_MODEL
DECISION_BACKEND = {"api": DECISION_API, "model": DECISION_MODEL}


def configured_model():
    model = os.environ.get("RSI_TEACHER_MODEL", MODEL)
    if model != MODEL and model not in ASTRA_MODELS:
        raise ValueError("教师中继未配置此模型")
    return model


def queue_directory(path=None):
    """发送端和核账工具选远端实验目录；旧实验仍是默认值。"""
    queue = Path(path or os.environ.get("RSI_TEACHER_REMOTE_QUEUE") or QUEUE)
    if queue == QUEUE:
        return queue
    if (queue.parent.parent != Path("/trisol/output") or queue.name != "teacher-queue"
            or not re.fullmatch(r"rsi-[A-Za-z0-9_-]+", queue.parent.name)):
        raise ValueError("需要 /trisol/output/rsi-<实验名>/teacher-queue 作为教师队列")
    return queue


def validate_payload(payload):
    fields = {"operation", "content", "schema"}
    if not isinstance(payload, dict):
        raise ValueError("无效的中继请求字段")
    if payload.get("operation") == "decision":
        if (set(payload) != fields | DECISION_BACKEND.keys()
                or any(payload[key] != value for key, value in DECISION_BACKEND.items())):
            raise ValueError("选令请求的 API 或模型不匹配")
    elif set(payload) != fields and not (set(payload) == fields | {"model"} and payload["model"] in ASTRA_MODELS):
        raise ValueError("无效的中继请求字段或教师模型")
    if payload["operation"] not in OPERATIONS or not isinstance(payload["schema"], dict):
        raise ValueError("无效的教师操作或输出格式")
    content = payload["content"]
    if not isinstance(content, list) or not 0 < len(content) <= 1200:
        raise ValueError("无效的教师输入数量")
    size = len(json.dumps(payload["schema"]).encode())
    for item in content:
        if not isinstance(item, dict):
            raise ValueError("教师输入必须为文本或内联 PNG")
        if set(item) == {"type", "text"} and item["type"] == "input_text" and isinstance(item["text"], str):
            size += len(item["text"].encode())
        elif (set(item) == {"type", "image_url"} and item["type"] == "input_image"
              and isinstance(item["image_url"], str) and item["image_url"].startswith("data:image/png;base64,iVBORw0KGgo")):
            size += len(item["image_url"])
        else:
            raise ValueError("教师输入只允许文本及内联 PNG")
    if size > MAX_BYTES:
        raise ValueError("教师输入过大")


def decode_envelope(blob):
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("解压后的教师输入过大")
    return json.loads(raw)


def unpack_response(response, identity, *, operation=None):
    if response.get("id") != identity:
        raise ValueError("回执的请求摘要不匹配")
    if "value" in response:
        backend = DECISION_BACKEND if operation == "decision" else {}
        if (set(response) != {"id", "value"} | backend.keys() or not isinstance(response["value"], dict)
                or any(response[key] != value for key, value in backend.items())):
            raise ValueError("中继成功回执的格式或后端与请求不符")
        return response["value"]
    error = response.get("error")
    if error == "exhausted":
        raise BudgetExceeded("教师预算不足")
    if error in {"budget", "unreconciled"}:
        raise BudgetError("教师费用账本或历史请求需要核对")
    if error == "expired":
        raise TimeoutError("教师请求已过期")
    if error == "input_count":
        raise AstraInputCountError("Astra 输入计数失败，未发送生成请求")
    raise RuntimeError("本机教师未产生有效结果")


def _check_pause(queue, *, require_live=False):
    if require_live and (queue / "stop").exists():
        raise ConnectionError("本轮教师持久中继已停止")
    marker = queue / "paused.json"
    if marker.exists():
        reason = read_json(marker).get("error")
        if reason == "exhausted":
            raise BudgetExceeded("本轮教师额度已暂停，新的图像请求未入队")
        raise BudgetError("本轮教师费用待核对，新的图像请求未入队")


def _require_live_stream(queue):
    deadline = time.monotonic() + HEARTBEAT_GRACE
    while True:
        _check_pause(queue, require_live=True)
        try:
            heartbeat = read_json(queue / "heartbeat.json")
        except FileNotFoundError:
            heartbeat = None
        except ValueError as exc:
            raise ConnectionError("本轮教师心跳格式无效") from exc
        if heartbeat is not None:
            if (not isinstance(heartbeat, dict) or heartbeat.get("transport") != "stream"
                    or heartbeat.get("model") != configured_model()
                    or heartbeat.get("decision_backend") != DECISION_BACKEND):
                raise ConnectionError("教师持久中继的传输模式或模型不匹配")
            stamp = heartbeat.get("time")
            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp > time.time():
                raise ConnectionError("本轮教师心跳时间无效")
            if time.time() - stamp <= HEARTBEAT_MAX_AGE:
                return
        # 回执落盘后，Mac 进入下一轮时才刷新心跳。
        if time.monotonic() >= deadline:
            raise ConnectionError("本轮教师持久中继无新鲜心跳")
        time.sleep(0.25)


def _read_reply(queue, path, identity, operation, *, require_live=False):
    try:
        reply = read_json(path)
    except ValueError as exc:
        if require_live:
            raise ConnectionError("本轮教师回执格式无效") from exc
        raise
    if require_live:
        if not isinstance(reply, dict) or reply.get("id") != identity:
            raise ConnectionError("本轮教师回执的请求摘要不匹配")
        if "value" not in reply:
            error = reply.get("error")
            if error == "invalid" and set(reply) == {"id", "error"}:
                raise ValueError("本机教师未产生有效结果")
            if not isinstance(error, str) or set(reply) != {"id", "error"} or error not in {
                "exhausted", "budget", "unreconciled", "expired", "input_count",
            }:
                raise ConnectionError("本轮教师回执的错误字段无效")
    if (set(reply) == {"id", "error"} and reply["id"] == identity
            and reply["error"] in {"exhausted", "budget", "unreconciled"}):
        # 暂停后不再传图。已排队的压缩包仍完整保存，已返回的结果仍可读取。
        with locked(queue / "budget-gate.lock"):
            # 此请求已在本机按完整上界占用预算。原始失败回执仍有效，只影响本次选令或标注。
            if reply["error"] == "unreconciled":
                archive = queue / "accounted-at-bound" / (identity + ".json")
                previous = read_json(archive) if archive.is_file() else {}
                if previous.get("cause_id") == identity and previous.get("error") == reply["error"]:
                    return unpack_response(reply, identity, operation=operation)
            if not (queue / "paused.json").exists():
                write_json(queue / "paused.json", {"cause_id": identity, "error": reply["error"], "time": time.time()})
            held = queue / "held"
            held.mkdir(exist_ok=True)
            for req in (queue / "requests").glob("*.json.gz"):
                if not (queue / "responses" / req.name[:-3]).exists() and not (held / req.name).exists():
                    req.rename(held / req.name)
    try:
        return unpack_response(reply, identity, operation=operation)
    except AstraInputCountError:
        raise
    except ValueError as exc:
        if require_live:
            raise ConnectionError("本轮教师回执的模型或格式不匹配") from exc
        raise


def request_payload(operation, content, schema):
    payload = {"operation": operation, "content": content, "schema": schema}
    if operation == "decision":
        # API 和模型进入摘要；旧版中继的字段白名单会拒绝该请求。
        payload.update(DECISION_BACKEND)
    else:
        model = configured_model()
        if model != MODEL:
            payload["model"] = model
    validate_payload(payload)
    return payload


def queue_request(operation, content, schema, *, require_live=False):
    try:
        queue = queue_directory(os.environ.get("RSI_TEACHER_QUEUE"))
    except ValueError as exc:
        if require_live:
            raise ConnectionError("第三版教师队列路径无效") from exc
        raise
    payload = request_payload(operation, content, schema)
    identity = digest(payload)
    req = queue / "requests" / (identity + ".json.gz")
    reply = queue / "responses" / (identity + ".json")
    if require_live and (queue / "stop").exists():
        raise ConnectionError("本轮教师持久中继已停止")
    if reply.is_file():
        return _read_reply(queue, reply, identity, operation, require_live=require_live)
    if require_live:
        _require_live_stream(queue)
    _check_pause(queue, require_live=require_live)
    with locked(queue / "locks" / (identity + ".lock")):
        if req.exists():
            deadline = decode_envelope(req.read_bytes())["expires"]
        else:
            deadline = time.time() + TTL
            raw = json.dumps({"expires": deadline, "payload": payload}, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()
            if len(raw) > MAX_BYTES:
                raise ValueError("教师请求过大")
            req.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=req.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    out.write(gzip.compress(raw, compresslevel=1))
                    out.flush()
                    os.fsync(out.fileno())
                    with locked(queue / "budget-gate.lock"):
                        _check_pause(queue, require_live=require_live)
                        os.replace(tmp, req)
                finally:
                    tmp.unlink(missing_ok=True)
    while not reply.exists():
        _check_pause(queue, require_live=require_live)
        if time.time() >= deadline:
            raise TimeoutError("等待本机教师超时")
        time.sleep(1)
    return _read_reply(queue, reply, identity, operation, require_live=require_live)


def process_one(identity, envelope, journal, request_api, budget, *, retry_unsubmitted=False):
    if not re.fullmatch(r"[0-9a-f]{64}", identity) or set(envelope) != {"payload", "expires"}:
        raise ValueError("无效的教师请求")
    payload = envelope["payload"]
    validate_payload(payload)
    if payload["operation"] != "decision" and payload.get("model", MODEL) != configured_model():
        raise ValueError("教师请求与中继模型不匹配")
    if digest(payload) != identity or not math.isfinite(envelope["expires"]):
        raise ValueError("教师请求摘要或时限无效")
    journal = Path(journal)
    result = journal / (identity + ".result.json")
    attempt = journal / (identity + ".attempt.json")
    with locked(journal / (identity + ".lock")):
        if result.exists():
            saved = read_json(result)
            if saved.get("id") != identity:
                raise BudgetError("本机回执摘要错误")
            return saved
        if attempt.exists():
            return {"id": identity, "error": "unreconciled"}
        if time.time() + 185 > envelope["expires"]:
            reply = {"id": identity, "error": "expired"}
        else:
            state = None
            try:
                state = budget.status()
                if state["blocked"] or state["reserved_microusd"]:
                    raise BudgetError("费用账本待核对")
                if state["remaining_microusd"] <= 0:
                    raise BudgetExceeded("本轮预算已用完")
                write_json(attempt, {"id": identity, "time": time.time()})
                directory = os.open(journal, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
                # 中断后，已有尝试记录的请求不会再次发给 API。
                value = request_api(payload["operation"], payload["content"], payload["schema"])
                if not isinstance(value, dict):
                    raise ValueError("教师输出格式无效")
                reply = {"id": identity, "value": value}
                if payload["operation"] == "decision":
                    reply.update(DECISION_BACKEND)
            except BudgetExceeded:
                reply = {"id": identity, "error": "exhausted"}
            except (BeforeSubmission, AstraInputCountError) as error:
                if retry_unsubmitted:
                    # 平台客户端仅在确认付费 POST 尚未提交时抛出这两个异常。
                    attempt.unlink()
                    raise
                reply = {"id": identity, "error": "input_count" if isinstance(error, AstraInputCountError)
                         else "unreconciled"}
            except BudgetError:
                # 模型/层级校验可在生成后失败；有本次未结预留时保留核账路径。
                try:
                    new_reservation = state is not None and not state["reserved_microusd"] and budget.status()["reserved_microusd"] > 0
                except BudgetError:
                    new_reservation = False
                reply = {"id": identity, "error": "unreconciled" if new_reservation else "budget"}
            except (ValueError, TypeError):
                # 记录了本次完整结算后出现的格式错误，只影响这次教师输出。
                after = budget.status()
                settled = after["settled"] > state["settled"] and not after["reserved_microusd"]
                reply = {"id": identity, "error": "invalid" if settled else "unreconciled"}
            except Exception:
                reply = {"id": identity, "error": "unreconciled"}
        write_json(result, reply)
        return reply
