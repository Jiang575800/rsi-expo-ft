"""通过平台回环 HTTP 代理复用到教师服务的已验证 TLS 连接。"""

import http.client
import ipaddress
import json
import select
import ssl
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit

from ._storage import digest, locked


class BeforeSubmission(ConnectionError):
    """CONNECT 或 TLS 准备失败，尚未提交付费请求。"""


class PlatformProxy:
    host = "api.openai.com"

    def __init__(self, url, root, budget):
        parts = urlsplit(url)
        try:
            loopback = ipaddress.ip_address(parts.hostname or "").is_loopback
        except ValueError:
            loopback = False
        if (not loopback or parts.scheme != "http" or not parts.port or parts.username is not None
                or parts.password is not None or parts.path not in ("", "/") or parts.query or parts.fragment):
            raise ValueError("教师代理须为指定端口的回环 HTTP 地址")
        self.address = (parts.hostname, parts.port)
        self.context = ssl.create_default_context()
        self.root = root
        self.budget = budget
        self.journal = budget.path.with_name(budget.path.name + ".requests")
        self.connection = None
        self.used = False
        self.network = []

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.used = False

    def _available(self):
        if self.connection is None or self.connection.sock is None:
            return False
        sock = self.connection.sock
        if not select.select([sock], [], [], 0)[0]:
            return True
        # TLS 1.3 握手后的控制记录也会使套接字可读。只在确认关闭或有意外 HTTP 数据时重连。
        timeout = sock.gettimeout()
        try:
            sock.setblocking(False)
            sock.recv(1)
        except ssl.SSLWantReadError:
            return True
        except OSError:
            return False
        finally:
            sock.settimeout(timeout)
        return False

    def prepare(self):
        if self._available():
            return
        self.close()
        for attempt in range(2):
            connection = http.client.HTTPSConnection(*self.address, timeout=180, context=self.context)
            connection.set_tunnel(self.host, 443, headers={"Host": self.host + ":443"})
            connection.auto_open = False
            start = time.monotonic()
            event = {"kind": "connect", "connected": False}
            self.network.append(event)
            try:
                connection.connect()
            except (OSError, http.client.HTTPException):
                connection.close()
                if attempt == 1:
                    raise BeforeSubmission("教师代理连接未建立，尚未发送付费请求") from None
            else:
                self.connection = connection
                event["connected"] = True
                return
            finally:
                event["elapsed_s"] = time.monotonic() - start

    def post_json(self, endpoint, key, payload):
        path = urlsplit(endpoint).path
        if (path not in ("/v1/decisions", "/v1/responses", "/v1/responses/input_tokens")
                or endpoint != "https://" + self.host + path):
            raise ValueError("教师代理只接受绑定到官方主机的教师接口")
        if path.endswith("/input_tokens"):
            self.prepare()
        # 付费请求已在预留预算前建连。开始写 POST 后，任何不完整响应均交给账本核对。
        connection = self.connection
        data = json.dumps(payload).encode("utf-8")
        event = dict(kind="post", path=path, reused=self.used)
        self.network.append(event)
        self.used = True
        start = time.monotonic()
        try:
            connection.request("POST", path, body=data,
                               headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            sent = time.monotonic()
            event["send_s"] = sent - start
            with connection.getresponse() as response:
                headers = time.monotonic()
                # http.client 在完整响应头就绪时返回。此处是 TTFB 的近似指标。
                event.update(http_status=response.status, response_headers_after_send_s=headers - sent)
                content = response.read()
                event["body_read_s"] = time.monotonic() - headers
                if response.will_close:
                    self.close()
                if not 200 <= response.status < 300:
                    raise HTTPError(endpoint, response.status, "教师 HTTP 请求失败", response.headers, None)
        except (OSError, http.client.HTTPException):
            self.close()
            raise
        return json.loads(content)

    def request(self, operation, content, schema, *, request_api):
        from . import relay

        payload = relay.request_payload(operation, content, schema)
        identity = digest(payload)
        start = time.monotonic()
        outcome = "interrupted"
        # process_one 根据单次调用前后的账本差分类错误。使用同一账本的客户端串行派发。
        with locked(self.journal / "platform-dispatch.lock"):
            self.network = []
            try:
                reply = relay.process_one(identity, {"payload": payload, "expires": time.time() + relay.TTL},
                                          self.journal, request_api, self.budget, retry_unsubmitted=True)
                outcome = reply.get("error", "ok")
                if outcome == "invalid":
                    raise ValueError("教师已结算的输出格式无效")
                return relay.unpack_response(reply, identity, operation=operation)
            finally:
                posts = [e for e in self.network if e["kind"] == "post"]
                record = dict(operation=operation, request_digest=identity, outcome=outcome,
                              elapsed_s=time.monotonic() - start, network=self.network,
                              connections=sum(e["connected"] for e in self.network if e["kind"] == "connect"),
                              wire_requests=len(posts), reused_requests=sum(e["reused"] for e in posts))
                with locked(self.root / "transport.lock"):
                    with (self.root / "transport.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
