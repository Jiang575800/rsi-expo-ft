"""将费用未知的单次教师请求按全额上界占款，并解除与它对应的队列暂停。"""
import argparse
import inspect
import json
import math
from pathlib import Path
import re

from expo_ft.subtasks import relay
from expo_ft.subtasks._storage import locked, read_json
from expo_ft.subtasks.budget import Budget, BudgetError
from scripts.libero_pro import local_teacher


def queue_state(directory, identity, accounted, expected_hash):
    """在训练机上执行，只返回操作、暂停摘要和归档状态。"""
    import fcntl
    import gzip
    import hashlib
    import json
    import math
    import os
    from pathlib import Path

    queue = Path(directory)
    archive_dir = queue / "accounted-at-bound"
    archive = archive_dir / (identity + ".json")
    paused = queue / "paused.json"
    response = queue / "responses" / (identity + ".json")
    failure = {"id": identity, "error": "unreconciled"}

    def marker(path):
        raw = path.read_bytes()
        value = json.loads(raw)
        if (set(value) != {"cause_id", "error", "time"} or value["cause_id"] != identity
                or value["error"] != "unreconciled" or type(value["time"]) not in (float, int)
                or not math.isfinite(value["time"])):
            raise ValueError("暂停原因不匹配")
        return hashlib.sha256(raw).hexdigest()

    def sync_dir(directory):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    with (queue / "budget-gate.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if json.loads(response.read_bytes()) != failure:
            raise ValueError("缺少对应的远端未知结果回执")
        limit = 96 * 1024**2  # 和 relay.MAX_BYTES 相同；此函数在无项目依赖的远端 Python 上执行。
        with gzip.open(queue / "requests" / (identity + ".json.gz"), "rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("请求过大")
        envelope = json.loads(raw)
        if set(envelope) != {"payload", "expires"}:
            raise ValueError("请求外层字段无效")
        payload = envelope["payload"]
        fields = {"operation", "content", "schema"}
        # 历史 Responses 回执和新 Decisions 回执都由完整请求摘要关联，核账不会重新派发。
        legacy = set(payload) == fields or (
            set(payload) == fields | {"model"} and payload["model"] in ("gpt-6-astra", "gpt-6.2-astra")
        )
        decision = (set(payload) == fields | {"api", "model"} and payload["operation"] == "decision"
                    and payload["api"] == "/v1/decisions" and payload["model"] == "gpt-6-luna")
        if not (legacy or decision):
            raise ValueError("请求字段无效")
        data = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(data.encode()).hexdigest() != identity:
            raise ValueError("远端请求内容与摘要不符")
        result = {"operation": payload["operation"], "marker_hash": None, "archived": archive.exists()}
        if result["archived"]:
            marker(archive)
            if identity not in accounted:
                raise ValueError("远端已有归档，本机账本缺少对应占款")
            if not paused.exists() or json.loads(paused.read_bytes()).get("cause_id") != identity:
                return result
        pause_hash = marker(paused)
        result["marker_hash"] = pause_hash
        if any((queue / "held").glob("*.json.gz")):
            raise ValueError("队列还有暂存请求")
        for req in (queue / "requests").glob("*.json.gz"):
            if not (queue / "responses" / req.name[:-3]).is_file():
                raise ValueError("队列还有等待回执的请求")
        for path in (queue / "responses").glob("*.json"):
            receipt = json.loads(path.read_bytes())
            if (receipt.get("error") == "unreconciled" and path != response
                    and path.stem not in accounted):
                raise ValueError("还有其他未经核算的远端未知回执")
        if expected_hash is not None:
            if pause_hash != expected_hash or identity not in accounted:
                raise ValueError("取证后暂停发生变化或尚未占款")
            archive_dir.mkdir(exist_ok=True)
            destination = archive
            if archive.exists():
                # 旧版训练进程可能再次读到同一失败回执，完整保留再次暂停的标记。
                destination = archive_dir / (identity + ".repause-" + pause_hash + ".json")
            paused.rename(destination)
            sync_dir(archive_dir)
            sync_dir(queue)
            result["archived"] = True
        return result


def remote_state(identity, accounted, expected_hash=None):
    code = (inspect.getsource(queue_state)
            + "\nimport json,sys\nprint(json.dumps(queue_state(*json.loads(sys.argv[1]))))")
    args = [str(relay.queue_directory()), identity, sorted(accounted), expected_hash]
    return json.loads(local_teacher.remote(code, json.dumps(args)))


def reconcile(path, reservation, identity):
    if not re.fullmatch(r"[0-9a-f]{32}", reservation) or not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("需要完整的预留编号和请求摘要")
    if not Path(path).is_absolute():
        raise ValueError("请提供本轮账本的绝对路径")
    budget = Budget(path)
    receipts = budget.path.with_name(budget.path.name + ".requests")
    with locked(receipts / (identity + ".lock")):
        with budget._transaction() as (status, reservations, *_):
            original = reservations.get(reservation)
            if status["blocked"] or original is None:
                raise BudgetError("账本已停用或未找到指定预留")
            accounted = {r["settlement"]["request_digest"] for r in reservations.values()
                         if r.get("settlement", {}).get("settlement_basis") == "upper_bound"}
            unresolved = {k for k, r in reservations.items() if "settlement" not in r}
            previous = original.get("settlement")
            if previous is not None:
                if previous.get("request_digest") != identity or previous.get("settlement_basis") != "upper_bound":
                    raise BudgetError("预留已按不同方式或请求核算")
            elif unresolved != {reservation} or identity in accounted:
                raise BudgetError("无法将唯一未知预留归属于指定请求")

        attempt = read_json(receipts / (identity + ".attempt.json"))
        result_path = receipts / (identity + ".result.json")
        if (set(attempt) != {"id", "time"} or attempt["id"] != identity
                or type(attempt["time"]) not in (float, int) or not math.isfinite(attempt["time"])
                or read_json(result_path) != {"id": identity, "error": "unreconciled"}):
            raise ValueError("本机缺少对应的原始尝试或未知回执")
        when = original["time_ns"]
        if not attempt["time"] <= when / 1e9 or when > result_path.stat().st_mtime_ns:
            raise ValueError("费用预留时间不在本机尝试与回执之间")
        remote = remote_state(identity, accounted)
        if remote["operation"] != original["operation"]:
            raise ValueError("远端操作与本机预留类型不符")
        if remote["marker_hash"] is not None:
            if unresolved - {reservation}:
                raise ValueError("账本还有其他未核算预留，保留队列暂停")
            for result in receipts.glob("*.result.json"):
                other = result.name.removesuffix(".result.json")
                if other == identity or other in accounted:
                    continue
                if read_json(result).get("error") == "unreconciled":
                    raise ValueError("还有其他本机未知回执")
                if result.stat().st_mtime_ns >= when:
                    other_attempt = receipts / (other + ".attempt.json")
                    if other_attempt.exists() and read_json(other_attempt)["time"] <= when / 1e9:
                        raise ValueError("本机多个请求的尝试时间与预留重叠")
            budget.settle_upper_bound(reservation, request_digest=identity)
            remote_state(identity, accounted | {identity}, remote["marker_hash"])
        elif previous is None or not remote["archived"]:
            raise ValueError("缺少与账本匹配的队列暂停或归档")
        return {"reservation": reservation, "request_digest": identity, "operation": original["operation"],
                "bound_microusd": original["bound_microusd"], "settlement_basis": "upper_bound"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", required=True, type=Path)
    parser.add_argument("--reservation", required=True)
    parser.add_argument("--request-digest", required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.budget, args.reservation, args.request_digest), ensure_ascii=False))


if __name__ == "__main__":
    main()
