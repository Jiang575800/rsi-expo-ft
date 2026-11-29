import os

from scripts.libero_pro.queue_stream import CHUNK, open_stream


def test_reconnect_delivers_inflight_request_and_confirms_durable_receipt(tmp_path):
    queue = tmp_path / "queue"
    requests = queue / "requests"
    requests.mkdir(parents=True)
    identity = "0a" * 32
    blob = os.urandom(CHUNK * 3 + 17)
    (requests / (identity + ".json.gz")).write_bytes(blob)
    heartbeat = {"decision_backend": {"api": "/v1/decisions", "model": "gpt-6-luna"}}
    with open_stream([], queue, {}) as stream:
        assert stream.next(heartbeat) == (identity, blob)
    with open_stream([], queue, {}) as stream:
        assert stream.next(heartbeat) == (identity, blob)
        receipt = {"id": identity, "value": {"subtask_id": "MAIN"}}
        stream.publish(receipt)
        (queue / "stop").touch()
        assert stream.next(heartbeat) is None
    import json
    assert json.loads((queue / "responses" / (identity + ".json")).read_bytes()) == receipt
    assert json.loads((queue / "heartbeat.json").read_bytes())["decision_backend"] == heartbeat["decision_backend"]
