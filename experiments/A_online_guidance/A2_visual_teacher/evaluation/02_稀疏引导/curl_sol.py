"""macOS 系统 curl 传输。密钥、图像及问题仅通过本次子进程的标准输入传递。"""

import json
import os
import re
import ssl
import subprocess

from cloud_sol import CloudTeacher, _HTTPError


URL = "https://api.openai.com/v1/responses"
_ROUTE = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")


def _send(payload):
    if (type(payload) is not dict or
            set(payload) != {"model", "reasoning", "store", "service_tier",
                             "max_output_tokens", "input", "text"} or
            payload["model"] != "gpt-6.2-sol" or payload["reasoning"] != {"effort": "low"} or
            payload["store"] is not False or payload["service_tier"] != "default" or
            payload["max_output_tokens"] != 512):
        raise ValueError("仅支持固定 Sol low 视觉选令请求")
    key = os.environ.get("RSI_TEACHER_API_KEY", "")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,2048}", key):
        raise _HTTPError(401)
    # 两次序列化使 curl 解开配置字符串后获得原始 JSON，换行不会引入新选项。
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    config = (f'header = "Authorization: Bearer {key}"\n'
              f'data-binary = {json.dumps(body, ensure_ascii=False)}\n')
    cmd = [
        "/usr/bin/curl", "--disable", "--silent", "--proto", "=https",
        "--no-insecure", "--no-location", "--max-redirs", "0", "--retry", "0",
        "--connect-timeout", "12", "--max-time", "45", "--max-filesize", "2000000",
        "--request", "POST", "--header", "Content-Type: application/json",
        "--config", "-", "--write-out", "\n%{http_code} %{ssl_verify_result} %header{retry-after}",
        "--url", URL,
    ]
    try:
        result = subprocess.run(
            cmd, input=config.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=50, env={k: os.environ[k] for k in _ROUTE if k in os.environ},
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError("教师请求超时") from None
    if result.returncode in (35, 51, 58, 59, 60, 77, 83, 90, 91):
        raise ssl.SSLError("教师接口 TLS 失败")
    if result.returncode in (5, 6, 7, 16, 18, 28, 52, 55, 56, 92):
        raise ConnectionError("教师连接失败")
    body, _, trailer = result.stdout.rpartition(b"\n")
    match = re.fullmatch(rb"(\d{3}) (\d+) (.*)", trailer)
    if result.returncode or not match:
        raise RuntimeError("系统 curl 传输异常")
    status, verify, delay = match.groups()
    if verify != b"0":
        raise ssl.SSLError("教师接口 TLS 未验证")
    if status != b"200":
        raise _HTTPError(int(status), int(delay) if delay.isdigit() else 0)
    try:
        return json.loads(body)
    except ValueError:
        raise RuntimeError("教师接口响应格式异常") from None


def local_teacher(out, max_calls):
    return CloudTeacher(out, max_calls, transport=_send)
