import json
import os
import select
import socket
import socketserver
import ssl
import subprocess
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from expo_ft.subtasks.budget import Budget, BudgetError
from expo_ft.subtasks.teacher import ASTRA_62_MODEL, AstraInputCountError, Teacher


class Origin(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        behavior = self.server.behaviors.popleft() if self.server.behaviors else "ok"
        if behavior == "drop":
            self.close_connection = True
            return
        if self.path.endswith("/input_tokens"):
            value = {"object": "response.input_tokens", "input_tokens": 100}
            if behavior == "bad_count":
                value = {}
        elif self.path.endswith("/responses"):
            result = self.server.outputs.popleft()
            value = {"model": ASTRA_62_MODEL, "service_tier": "default", "status": "completed",
                     "usage": {"input_tokens": 100, "output_tokens": 10},
                     "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(result)}]}]}
        else:
            value = {"model": "gpt-6-luna", "usage": {"input_tokens": 100, "output_tokens": 0},
                     "answers": [{"type": "choice", "name": "subtask_id", "choice": "MAIN"}]}
        reply = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(reply)))
        if behavior == "close":
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(reply)
        if behavior == "idle_close":
            self.close_connection = True


class Tunnel(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        if not line:
            return
        assert line.split()[:2] == [b"CONNECT", b"api.openai.com:443"]
        while self.rfile.readline() not in (b"", b"\r\n"):
            pass
        self.server.connects += 1
        self.request.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
        with self.server.context.wrap_socket(self.request, server_side=True) as tls:
            Origin(tls, self.client_address, self.server)


@pytest.fixture
def service(tmp_path, monkeypatch):
    cert, key = tmp_path / "local-ca.pem", tmp_path / "server.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=api.openai.com", "-addext", "subjectAltName=DNS:api.openai.com",
                    "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Tunnel) as server:
        server.daemon_threads = True
        server.context = context
        server.calls, server.connects = [], 0
        server.behaviors, server.outputs = deque(), deque()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))
        monkeypatch.setenv("RSI_TEACHER_PROXY", f"http://127.0.0.1:{server.server_address[1]}")
        monkeypatch.setenv("RSI_TEACHER_MODEL", ASTRA_62_MODEL)
        monkeypatch.setenv("RSI_TEACHER_QUEUE", "stale-mode-must-not-dispatch")
        budget = Budget.initialize(tmp_path / "budget.jsonl")
        monkeypatch.setenv("RSI_TEACHER_BUDGET", str(budget.path))
        def make():
            return Teacher(tmp_path / "trial", model=ASTRA_62_MODEL, api_key="fixture-private-key",
                           v3_horizon=10, transport="platform_proxy")
        try:
            yield SimpleNamespace(server=server, budget=budget, teacher=make)
        finally:
            server.shutdown()
            thread.join()


def decide(teacher, step):
    return teacher.request("decision", [{"type": "input_text", "text": str(step)}], {"MAIN": "Main", "SUB": "Sub"})


def test_keep_alive_close_and_receipt_reuse(service):
    teacher = service.teacher()
    try:
        service.server.behaviors.extend(["ok", "close", "ok"])
        for step in (25, 50, 75):
            assert decide(teacher, step) == {"subtask_id": "MAIN"}
        assert service.server.connects == 2
        teacher.close()
        decide(teacher, 100)
        assert service.server.connects == 3
        teacher.close()
        assert decide(service.teacher(), 100) == {"subtask_id": "MAIN"}
        assert len(service.server.calls) == service.budget.status()["settled"] == 4
        records = [json.loads(row) for row in (teacher.root / "transport.jsonl").read_text().splitlines()]
        assert sum(r["reused_requests"] for r in records) == 1
        assert sum(r["wire_requests"] for r in records) == 4
        assert records[-1]["wire_requests"] == 0
        assert records[-1]["network"] == []
        assert [event["kind"] for event in records[0]["network"]] == ["connect", "post"]
        assert records[0]["network"][0]["elapsed_s"] >= 0
        warm = records[1]["network"][0]
        assert warm["kind"] == "post" and warm["reused"] is True
        assert warm["path"] == "/v1/decisions" and warm["http_status"] == 200
        assert min(warm[k] for k in ("send_s", "response_headers_after_send_s", "body_read_s")) >= 0
        assert "fixture-private-key" not in repr(records)
    finally:
        teacher.close()


def test_lost_reply_remains_pending_after_restart(service):
    teacher = service.teacher()
    service.server.behaviors.append("drop")
    with pytest.raises(BudgetError):
        decide(teacher, 25)
    teacher.close()
    with pytest.raises(BudgetError):
        decide(service.teacher(), 25)
    assert len(service.server.calls) == 1
    assert service.budget.status()["reservations"] == 1
    assert service.budget.status()["reserved_microusd"] > 0


def test_offline_proxy_can_resume_without_prior_reservation(service, monkeypatch):
    online = os.environ["RSI_TEACHER_PROXY"]
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        monkeypatch.setenv("RSI_TEACHER_PROXY", f"http://127.0.0.1:{unused.getsockname()[1]}")
        with pytest.raises(ConnectionError):
            decide(service.teacher(), 25)
    assert service.budget.status()["reservations"] == 0
    monkeypatch.setenv("RSI_TEACHER_PROXY", online)
    teacher = service.teacher()
    try:
        assert decide(teacher, 25) == {"subtask_id": "MAIN"}
        assert service.budget.status()["settled"] == 1
    finally:
        teacher.close()


@pytest.mark.parametrize("uri", ["http://192.0.2.1:5000", "http://user@127.0.0.1:1234",
                                 "http://127.0.0.1:1234/path", "https://127.0.0.1:1234"])
def test_requires_loopback_http_proxy(service, monkeypatch, uri):
    monkeypatch.setenv("RSI_TEACHER_PROXY", uri)
    with pytest.raises(ValueError):
        service.teacher()
    assert not service.server.calls


def test_closes_stale_idle_socket_before_next_paid_request(service):
    teacher = service.teacher()
    try:
        service.server.behaviors.append("idle_close")
        decide(teacher, 25)
        assert select.select([teacher._proxy.connection.sock], [], [], 2)[0]
        decide(teacher, 50)
        assert service.server.connects == 2
        assert len(service.server.calls) == service.budget.status()["settled"] == 2
    finally:
        teacher.close()


def test_menu_recovers_interrupted_audit_without_repeating_paid_candidate(service):
    main = "close the top drawer of the cabinet"
    service.server.outputs.append({"subtasks": [{"subtask_id": "CLOSE", "instruction": main}]})
    service.server.behaviors.extend(["ok", "ok", "bad_count"])
    first = service.teacher()
    try:
        with pytest.raises(AstraInputCountError):
            first.build_menu(main)
        assert service.budget.status()["settled"] == 1
        assert service.budget.status()["reserved_microusd"] == 0
    finally:
        first.close()
    service.server.outputs.append({"complete": True, "reason": "the top drawer is specified",
                                   "checks": [{"subtask_id": "CLOSE", "preserved": True, "reason": "correct drawer"}]})
    resumed = service.teacher()
    try:
        assert resumed.build_menu(main) == {"MAIN": main, "CLOSE": main}
        assert len([p for p, _ in service.server.calls if p == "/v1/responses"]) == 2
        assert service.budget.status()["settled"] == 2
    finally:
        resumed.close()


def test_v4_guide_counts_the_same_wire_input_and_reuses_paid_receipt(service, tmp_path, monkeypatch):
    import numpy as np
    from expo_ft.subtasks.budget import BudgetExceeded

    budget = Budget.initialize_v4(tmp_path / "round.jsonl")
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(budget.path))
    main = "close the top drawer of the cabinet"
    obs = {"image": np.zeros((2, 2, 3), np.uint8), "wrist_image": np.ones((2, 2, 3), np.uint8),
           "state": np.zeros(8, np.float32)}
    service.server.outputs.append({"instruction": main})
    for _ in range(2):
        teacher = service.teacher()
        try:
            assert teacher.guide(obs, main, episode_id="trial", step=0, history=[]) == main
        finally:
            teacher.close()
    (count_path, count), (paid_path, paid) = service.server.calls
    assert (count_path, paid_path) == ("/v1/responses/input_tokens", "/v1/responses")
    assert count == {key: paid[key] for key in ("model", "input", "text", "reasoning")}
    assert paid["model"] == "gpt-6.2-astra" and paid["max_output_tokens"] == 512
    assert paid["service_tier"] == "default" and paid["store"] is False
    assert paid["prompt_cache_options"] == {"mode": "explicit"} and "tools" not in paid
    assert paid["text"]["format"]["name"] == "guide"
    assert paid["input"][0]["content"][-1]["image_url"].startswith("data:image/png;base64,")
    _, reserved, settled = [json.loads(line) for line in budget.path.read_text().splitlines()]
    assert reserved["operation"] == "guide" and reserved["bound_microusd"] == 21_792
    assert settled["actual_microusd"] == 1_200
    assert budget.status()["remaining_microusd"] == 19_998_800
    receipt = budget.reserve(19_998_800 - 21_791, operation="guide")
    budget.settle_upper_bound(receipt, request_digest="a" * 64)
    teacher = service.teacher()
    try:
        with pytest.raises(BudgetExceeded):
            teacher.guide(obs, main, episode_id="another", step=0, history=[])
    finally:
        teacher.close()
    assert [path for path, _ in service.server.calls] == [count_path, paid_path, count_path]
    assert budget.status()["remaining_microusd"] == 21_791
    assert service.budget.status()["reservations"] == 0
