import hashlib
import json

import pytest

from expo_ft.subtasks.budget import Budget, BudgetError, BudgetExceeded, LIMIT_MICROUSD


REQUEST_DIGEST = hashlib.sha256(b"synthetic complete request").hexdigest()
USAGE = {"input_tokens": 2, "output_tokens": 1}


def test_upper_bound_keeps_entire_reservation_spent_across_reopens(tmp_path):
    path = tmp_path / "budget.jsonl"
    budget = Budget.initialize(path)
    measured = budget.reserve(20, operation="menu")
    budget.settle(measured, 7, usage=USAGE)
    receipt = budget.reserve(LIMIT_MICROUSD - 7, operation="decision")
    prefix = path.read_bytes()
    budget.settle_upper_bound(receipt, request_digest=REQUEST_DIGEST)
    ledger = path.read_bytes()
    assert ledger.startswith(prefix)
    event = json.loads(ledger[len(prefix):])
    assert event["type"] == "settle" and event["id"] == receipt
    assert event["actual_microusd"] == LIMIT_MICROUSD - 7
    assert event["settlement_basis"] == "upper_bound" and event["usage"] is None
    assert event["request_digest"] == REQUEST_DIGEST and event["operation"] == "decision"

    reader = Budget(path)
    reader.settle_upper_bound(receipt, request_digest=REQUEST_DIGEST)
    with pytest.raises(BudgetError):
        reader.settle_upper_bound(receipt, request_digest="0" * 64)
    with pytest.raises(BudgetError):
        reader.settle(receipt, LIMIT_MICROUSD - 7, usage=USAGE)
    with pytest.raises(BudgetError):
        reader.settle_upper_bound(measured, request_digest=REQUEST_DIGEST)
    with pytest.raises(BudgetExceeded):
        reader.reserve(1, operation="annotate")
    assert path.read_bytes() == ledger
    assert reader.status() == dict(limit_microusd=LIMIT_MICROUSD, spent_microusd=LIMIT_MICROUSD,
                                   reserved_microusd=0, remaining_microusd=0,
                                   reservations=2, settled=2, blocked=False)


@pytest.mark.parametrize("digest", [None, False, "x" * 64, "a" * 63, "A" * 64])
def test_invalid_request_identity_preserves_reservation(tmp_path, digest):
    budget = Budget.initialize(tmp_path / "budget.jsonl")
    receipt = budget.reserve(100, operation="annotate")
    before = budget.path.read_bytes()
    with pytest.raises(BudgetError):
        budget.settle_upper_bound(receipt, request_digest=digest)
    with pytest.raises(BudgetError):
        budget.settle_upper_bound("no-such-reservation", request_digest=REQUEST_DIGEST)
    assert budget.path.read_bytes() == before


@pytest.mark.parametrize("updates", [
    {"actual_microusd": 99}, {"actual_microusd": True}, {"usage": USAGE}, {"request_digest": 1},
    {"operation": "menu"}, {"settlement_basis": "unrecognized"}, {"settlement_basis": None},
])
def test_reader_rejects_inconsistent_upper_bound_records_with_valid_hash(tmp_path, updates):
    path = tmp_path / "budget.jsonl"
    budget = Budget.initialize(path)
    receipt = budget.reserve(100, operation="annotate")
    event = dict(type="settle", id=receipt, operation="annotate", actual_microusd=100, usage=None,
                 request_digest=REQUEST_DIGEST, settlement_basis="upper_bound", time_ns=1)
    event.update(updates)
    with path.open("ab") as stream:
        stream.write((json.dumps(event) + "\n").encode())
    path.with_name(path.name + ".head").write_bytes(hashlib.sha256(path.read_bytes()).digest())
    with pytest.raises(BudgetError):
        Budget(path)
