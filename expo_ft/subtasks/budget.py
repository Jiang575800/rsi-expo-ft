"""跨进程共享的教师费用账本。费用一律使用整数微美元。"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from ._storage import locked


LIMIT_MICROUSD = 10_000_000
AUTHORIZED_LIMIT_MICROUSD = 15_000_000
_LIMIT_AUTHORIZATION = "user-20261128-shared-total-15-usd"
V4_LIMIT_MICROUSD = 20_000_000
_V4_AUTHORIZATION = "user-20261207-v4-shared-total-20-usd"
_OPERATIONS = {"menu", "decision", "annotate", "guide"}
_TOKEN_FIELDS = {"input_tokens", "cached_tokens", "output_tokens", "total_tokens", "reasoning_tokens"}


class BudgetError(RuntimeError):
    """账本异常或响应计费不确定。调用方须保留现有预留。"""


class BudgetExceeded(BudgetError):
    """余额不足以覆盖下一次请求的完整费用上界。"""


def _amount(value):
    if type(value) is not int or value < 0:
        raise BudgetError("费用和 token 数须为非负整数")
    return value


def _validate_request_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise BudgetError("请求摘要必须为小写 SHA-256")


def _usage(counts):
    if not isinstance(counts, dict) or not {"input_tokens", "output_tokens"} <= counts.keys():
        raise BudgetError("响应缺少已确证的输入或输出 token 数")
    safe = {k: _amount(counts[k]) for k in _TOKEN_FIELDS if k in counts}
    for details in ("input_tokens_details", "output_tokens_details"):
        nested = counts.get(details)
        if nested is not None:
            if not isinstance(nested, dict):
                raise BudgetError("无效的 token 明细")
            safe[details] = {k: _amount(nested[k]) for k in _TOKEN_FIELDS if k in nested}
    # Only known numeric fields can enter the audit log.
    return safe


def _sync(stream):
    stream.flush()
    os.fsync(stream.fileno())


class Budget:
    """首次使用须显式 initialize。常规打开、预留、结算均不会创建新账本。"""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.status()

    @classmethod
    def initialize(cls, path):
        return cls._initialize(Path(path).resolve(), version=1)

    @classmethod
    def initialize_v4(cls, path):
        """本轮所有训练进程共用同一绝对路径。只新建或重开本轮账本，禁止迁移旧账。"""
        path = Path(path)
        if not path.is_absolute():
            raise BudgetError("第四版共享账本必须使用绝对路径")
        path = path.resolve()
        # 首次并发初始化时，其他进程不能提前读取尚未写完的 .head。
        with locked(path.with_name(path.name + ".init.lock")):
            if not path.exists() and path.with_name(path.name + ".requests").exists():
                raise BudgetError("存在历史请求回执但缺少账本，禁止重新初始化")
            budget = cls._initialize(path, version=2)
            if budget.status()["limit_microusd"] != V4_LIMIT_MICROUSD:
                raise BudgetError("第四版需要本轮独立账本，不能沿用或扩大历史预算")
            return budget

    @classmethod
    def _initialize(cls, path, *, version):
        path.parent.mkdir(parents=True, exist_ok=True)
        head = path.with_name(path.name + ".head")
        try:
            guard = head.open("xb+")
        except FileExistsError:
            return cls(path)
        # The head file is also the stable interprocess lock. It remains if initialisation fails.
        try:
            with guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                with path.open("xb") as journal:
                    event = {"type": "open", "id": uuid.uuid4().hex, "limit_microusd": LIMIT_MICROUSD,
                             "version": version, "time_ns": time.time_ns()}
                    if version == 2:
                        event.update(limit_microusd=V4_LIMIT_MICROUSD, authorization=_V4_AUTHORIZATION)
                    cls._append(guard, journal, hashlib.sha256(), event)
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        except OSError as exc:
            raise BudgetError("初始化账本失败，旧文件不会被替换") from exc
        return cls(path)

    @staticmethod
    def _append(guard, journal, digest, event):
        line = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
        journal.seek(0, os.SEEK_END)
        journal.write(line)
        _sync(journal)
        digest.update(line)
        guard.seek(0)
        guard.write(digest.digest())
        _sync(guard)

    @contextmanager
    def _transaction(self):
        head = self.path.with_name(self.path.name + ".head")
        try:
            with head.open("rb+") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                with self.path.open("rb+") as journal:
                    digest = hashlib.sha256()
                    reservations = {}
                    spent = reserved = settled = 0
                    blocked = False
                    limit = LIMIT_MICROUSD
                    ledger_id = None
                    for n, line in enumerate(journal):
                        event = json.loads(line)
                        kind, identity = event["type"], event["id"]
                        if n == 0:
                            limit = _amount(event["limit_microusd"])
                            version = _amount(event["version"])
                            legacy = version == 1 and limit == LIMIT_MICROUSD
                            v4 = (version == 2 and limit == V4_LIMIT_MICROUSD
                                  and event.get("authorization") == _V4_AUTHORIZATION)
                            if kind != "open" or not (legacy or v4):
                                raise BudgetError("费用上限、授权或账本版本不匹配")
                            ledger_id = hashlib.sha256(line).hexdigest()
                        elif kind == "limit_change":
                            if (limit != LIMIT_MICROUSD or event["from_microusd"] != limit
                                    or event["to_microusd"] != AUTHORIZED_LIMIT_MICROUSD
                                    or identity != _LIMIT_AUTHORIZATION or event["ledger_id"] != ledger_id
                                    or event["previous_sha256"] != digest.hexdigest()):
                                raise BudgetError("预算调整不符合原账本、历史摘要或用户授权")
                            limit = AUTHORIZED_LIMIT_MICROUSD
                        elif kind == "reserve":
                            bound = _amount(event["bound_microusd"])
                            if blocked or not bound or identity in reservations or spent + reserved + bound > limit:
                                raise BudgetError("发现无效的历史预留")
                            if event["operation"] not in _OPERATIONS:
                                raise BudgetError("预留中的教师操作无效")
                            reservations[identity] = event
                            reserved += bound
                        elif kind == "settle":
                            original = reservations[identity]
                            if "settlement" in original:
                                raise BudgetError("发现重复结算")
                            actual = _amount(event["actual_microusd"])
                            if "settlement_basis" in event:
                                if (event["settlement_basis"] != "upper_bound" or event["usage"] is not None
                                        or actual != original["bound_microusd"]
                                        or event["operation"] != original["operation"]):
                                    raise BudgetError("按上界结算的记录与原预留不一致")
                                _validate_request_digest(event["request_digest"])
                            else:
                                _usage(event["usage"])
                            original["settlement"] = event
                            reserved -= original["bound_microusd"]
                            spent += actual
                            settled += 1
                            blocked |= actual > original["bound_microusd"]
                        else:
                            raise BudgetError("未知的费用记录")
                        digest.update(line)
                    if not journal.tell() or guard.read() != digest.digest():
                        raise BudgetError("费用账本不完整或校验失败")
                    state = dict(limit_microusd=limit, spent_microusd=spent,
                                 reserved_microusd=reserved, reservations=len(reservations), settled=settled,
                                 remaining_microusd=0 if blocked else limit - spent - reserved,
                                 blocked=blocked)
                    yield state, reservations, guard, journal, digest
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise BudgetError("无法读取或持久提交费用账本") from exc

    def status(self):
        with self._transaction() as (state, *_):
            return state

    def authorize_limit(self, limit_microusd, *, expected_ledger_id):
        """在已有账本中持久追加本轮明确授权的总额调整，可重复调用。"""
        if _amount(limit_microusd) != AUTHORIZED_LIMIT_MICROUSD:
            raise BudgetError("请求的预算上限超出本次授权")
        _validate_request_digest(expected_ledger_id)
        with self._transaction() as (state, _, guard, journal, digest):
            journal.seek(0)
            if hashlib.sha256(journal.readline()).hexdigest() != expected_ledger_id:
                raise BudgetError("授权指向另一本费用账本")
            if state["limit_microusd"] == limit_microusd:
                return
            if state["limit_microusd"] != LIMIT_MICROUSD:
                raise BudgetError("历史预算调整不可用于本轮独立账本")
            self._append(guard, journal, digest, {
                "type": "limit_change", "id": _LIMIT_AUTHORIZATION, "ledger_id": expected_ledger_id,
                "from_microusd": state["limit_microusd"], "to_microusd": limit_microusd,
                "previous_sha256": digest.hexdigest(), "time_ns": time.time_ns(),
            })

    def reserve(self, upper_bound_microusd, *, operation):
        bound = _amount(upper_bound_microusd)
        if not bound or operation not in _OPERATIONS:
            raise BudgetError("预留需要正费用上界和有效教师操作")
        with self._transaction() as (state, _, guard, journal, digest):
            if state["blocked"]:
                raise BudgetError("费用超出预留上界，账本已停用新请求")
            if bound > state["remaining_microusd"]:
                raise BudgetExceeded("教师 API 剩余额度不足以覆盖这次请求")
            receipt = uuid.uuid4().hex
            self._append(guard, journal, digest, {"type": "reserve", "id": receipt, "operation": operation,
                                                  "bound_microusd": bound, "time_ns": time.time_ns()})
            return receipt

    def settle(self, receipt, actual_microusd, *, usage):
        actual = _amount(actual_microusd)
        counts = _usage(usage)
        with self._transaction() as (_, reservations, guard, journal, digest):
            if receipt not in reservations:
                raise BudgetError("费用预留不存在")
            original = reservations[receipt]
            previous = original.get("settlement")
            if previous is None:
                self._append(guard, journal, digest, {"type": "settle", "id": receipt, "usage": counts,
                                                      "actual_microusd": actual, "time_ns": time.time_ns()})
            elif (previous["actual_microusd"], previous["usage"]) != (actual, counts):
                raise BudgetError("同一预留的两次结算不一致")
            if actual > original["bound_microusd"]:
                raise BudgetError("已记录超出预留的实际费用，后续请求已停止")

    def settle_upper_bound(self, receipt, *, request_digest):
        """已核对请求身份且缺少计费用量时，永久按原预留上界扣减实验预算。"""
        _validate_request_digest(request_digest)
        with self._transaction() as (_, reservations, guard, journal, digest):
            if receipt not in reservations:
                raise BudgetError("费用预留不存在")
            original = reservations[receipt]
            previous = original.get("settlement")
            if previous is not None:
                if previous.get("settlement_basis") != "upper_bound" or previous["request_digest"] != request_digest:
                    raise BudgetError("同一预留的两次结算不一致")
                return
            # 使用原有 settle 类型，使运行中的旧 worker 也会把整个上界计入实验支出。
            self._append(guard, journal, digest, {
                "type": "settle", "id": receipt, "operation": original["operation"],
                "settlement_basis": "upper_bound", "request_digest": request_digest, "usage": None,
                "actual_microusd": original["bound_microusd"], "time_ns": time.time_ns(),
            })
