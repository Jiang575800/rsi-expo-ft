"""Sol low 的单次 HTTPS 传输。上层负责申请预算、记账和校验返回的选令。"""

import http.client
import ipaddress
import json
import os
import ssl
from contextlib import closing
from urllib.parse import urlsplit

HOST = "api.openai.com"


class TransportError(RuntimeError):
    """仅向调用者提供不含正文、凭据或代理地址的错误。"""


def _proxy(env):
    url = env.get("RSI_SOL_PROXY") or env.get("RSI_TEACHER_PROXY")
    if not url and env.get("RSI_TEACHER_TRANSPORT") != "platform_proxy":
        return None
    if url and not any(c.isspace() for c in url):
        try:
            parts = urlsplit(url)
            addr = ipaddress.ip_address(parts.hostname or "")
            if (
                parts.scheme == "http"
                and addr.is_loopback
                and parts.port
                and parts.username is None
                and parts.path in ("", "/")
                and not parts.query
                and not parts.fragment
                and "%" not in str(addr)
            ):
                return str(addr), parts.port
        except ValueError:
            pass
    raise TransportError("代理须为带端口的回环 HTTP 地址")


class ResponsesTransport:
    def __call__(self, payload: dict) -> dict:
        if (
            type(payload) is not dict
            or payload.get("model") != "gpt-6.2-sol"
            or payload.get("reasoning") != {"effort": "low"}
            or payload.get("store") is not False
            or payload.get("service_tier") != "default"
            or payload.get("stream", False) is not False
        ):
            raise TransportError("仅允许 Sol low 标准档、非流式且不存储的请求")
        proxy = _proxy(os.environ)
        key = os.environ.get("RSI_TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise TransportError("运行环境未注入有效的教师凭据")
        reason = "请求失败或返回格式异常，请先核账"
        try:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_default_certs()
            conn = http.client.HTTPSConnection(
                *(proxy or (HOST, 443)), timeout=180, context=context
            )
            with closing(conn):
                conn.set_debuglevel(0)
                if proxy:
                    conn.set_tunnel(HOST, 443, headers={"Host": HOST + ":443"})
                conn.request(
                    "POST",
                    "/v1/responses",
                    body=data,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + key,
                    },
                )
                with conn.getresponse() as response:
                    if 200 <= response.status < 300:
                        result = json.loads(response.read())
                        if isinstance(result, dict):
                            return result
                    else:
                        reason = f"教师接口返回 HTTP {int(response.status)}，请先核账"
        except Exception:  # noqa: BLE001 — 底层异常可能带请求头，不传递原异常链
            reason = "教师连接或解码异常，请先核账"
        raise TransportError(reason)
