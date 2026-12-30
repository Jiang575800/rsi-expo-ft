"""云端 Sol low。一次发送占用一次额度，只有完成校验的相同请求才可复用。"""

import fcntl
import hashlib
import http.client
import json
import os
import ssl
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "online_sol.py").exists():
    sys.path.insert(0, str(HERE.parent / "在线引导复核-20261220"))
from online_sol import EFFORT, MODEL, VERSION, decode, frame_pair, make_request
from sol_transport import HOST, _proxy


class BudgetExhausted(RuntimeError):
    """达到本次实验的请求上限。"""


class TeacherError(RuntimeError):
    """瞬时错误已达重试上限，没有教师决定。"""


class _HTTPError(Exception):
    def __init__(self, status, delay=0):
        self.status, self.delay = status, delay


def _send(payload):
    """凭据只从当前进程取得。固定官方 TLS 目标，拒绝重定向。"""
    key = os.environ.get("RSI_TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise _HTTPError(401)
    proxy = _proxy(os.environ)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    with closing(http.client.HTTPSConnection(
        *(proxy or (HOST, 443)), context=context, timeout=45
    )) as conn:
        conn.set_debuglevel(0)
        if proxy:
            conn.set_tunnel(HOST, 443, headers={"Host": HOST + ":443"})
        conn.request("POST", "/v1/responses", body=json.dumps(payload).encode(),
                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                delay = response.getheader("Retry-After", "")
                raise _HTTPError(response.status, int(delay) if delay.isdecimal() else 0)
            return json.loads(response.read(2_000_000))


class CloudTeacher:
    frame_pair = staticmethod(frame_pair)
    recoverable_errors = (TeacherError,)

    def __init__(self, out: Path, max_calls: int, *, transport=None):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("调用上限须为正整数")
        self.limit = max_calls
        self.transport = _send if transport is None else transport
        self._guard = threading.Lock()
        self._locks = {}
        self._pending = {}
        self.cache = {}
        self.calls = self.hits = self.inputs = self.outputs = self.failed = 0
        self.seconds = self._offset = 0
        self.journal = Path(out) / "Sol请求.jsonl"
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self.journal.touch(mode=0o600, exist_ok=True)
        with self.journal.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            for line in stream:
                if not line.endswith(b"\n"):
                    raise RuntimeError("教师账本末行不完整，需核对")
                self._apply(json.loads(line))
            self._offset = stream.tell()

    @staticmethod
    def _key(row):
        return tuple(row[k] for k in ("init_id", "seed", "step", "mode", "request_hash"))

    def _apply(self, row):
        key = self._key(row)
        n, status = row["call"], row["status"]
        if (row["model"], row["effort"], row["version"]) != (MODEL, EFFORT, VERSION):
            raise RuntimeError("账本协议不符")
        if status == "pending" and n == self.calls + 1:
            self.calls = n
            self._pending[n] = key
        elif status == "cached" and self.cache.get(key, {}).get("call") == n:
            self.hits += 1
        elif status in ("completed", "failed") and self._pending.pop(n, None) == key:
            self.inputs += row.get("input_tokens", 0)
            self.outputs += row.get("output_tokens", 0)
            self.seconds += row["seconds"]
            if status == "failed":
                self.failed += 1
            elif row["choice"] in ("MAIN", "PUT"):
                self.cache[key] = row
            else:
                raise RuntimeError("账本选令越界")
        else:
            raise RuntimeError("教师账本序号或状态异常")

    def _record(self, row):
        # 只允许同一个执行器追加。并行请求分别落盘，不持锁等待网络。
        data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self.journal.open("ab") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            if os.fstat(stream.fileno()).st_size != self._offset:
                raise RuntimeError("教师账本已被其他进程修改")
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            self._offset += len(data)
        self._apply(row)

    def ask(self, init, seed, step, mode, frames):
        payload = make_request(mode, frames)
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        base = dict(init_id=int(init), seed=int(seed), step=int(step), mode=mode,
                    request_hash=digest, model=MODEL, effort=EFFORT, version=VERSION)
        key = self._key(base)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            with self._guard:
                if key in self.cache:
                    item = self.cache[key]
                    self._record(dict(base, status="cached", call=item["call"]))
                    return dict(item, cached=True)
            return self._request(base, payload)

    def _request(self, base, payload):
        for attempt in range(3):
            with self._guard:
                if self.calls >= self.limit:
                    raise BudgetExhausted("已达到教师请求上限，包含重试和未决请求")
                row = dict(base, call=self.calls + 1, cached=False, attempt=attempt + 1)
                self._record(dict(row, status="pending", time=time.time()))
            start = time.monotonic()
            transient, delay = False, 0
            try:
                body = self.transport(payload)
                for k in ("input_tokens", "output_tokens"):
                    count = body["usage"][k]
                    if type(count) is not int or count < 0:
                        raise ValueError
                    row[k] = count
                row.update(choice=decode(body), actual_model=body["model"], status="completed")
            except _HTTPError as exc:
                row["error"] = f"HTTP {exc.status}"
                transient = exc.status in (408, 429, 500, 502, 503, 504)
                delay = exc.delay
            except ssl.SSLError:
                row["error"] = "TLS 验证失败"
            except (TimeoutError, ConnectionError, http.client.IncompleteRead):
                row["error"] = "超时或连接中断"
                transient = True
            except Exception:
                row["error"] = "传输配置或模型回执不合规"
            row.update(seconds=time.monotonic() - start, time=time.time())
            row.setdefault("status", "failed")
            with self._guard:
                self._record(row)
            if row["status"] == "completed":
                return row.copy()
            if not transient or delay > 300:
                raise RuntimeError("教师请求停止，" + row["error"])
            if attempt < 2:
                if self.calls >= self.limit:
                    raise BudgetExhausted("重试前已达教师请求上限")
                time.sleep(max(delay, 2 ** (attempt + 1)))
        raise TeacherError("三次请求均遇到临时故障，无有效选令")

    def stats(self):
        with self._guard:
            return {
                "模型": MODEL, "推理强度": EFFORT, "版本": VERSION,
                "外部教师调用": self.calls, "复用次数": self.hits,
                "阶段调用上限": self.limit, "失败次数": self.failed,
                "未决次数": len(self._pending), "输入token": self.inputs,
                "输出token": self.outputs, "教师等待秒": self.seconds,
            }
