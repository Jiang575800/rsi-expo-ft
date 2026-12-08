from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

import pytest

from expo_ft.subtasks.budget import Budget, BudgetError, BudgetExceeded, LIMIT_MICROUSD


def reserve_one_dollar(path):
    try:
        return Budget(path).reserve(1_000_000, operation="decision")
    except BudgetExceeded:
        return None


def test_concurrent_experiments_share_one_fixed_cap(tmp_path):
    path = tmp_path / "joint.jsonl"
    Budget.initialize(path)
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as workers:
        results = list(workers.map(reserve_one_dollar, [path] * 24))
    receipts = {value for value in results if value}
    assert len(receipts) == 10
    assert Budget.initialize(path).status() == dict(
        limit_microusd=10_000_000, spent_microusd=0, reserved_microusd=10_000_000,
        remaining_microusd=0, settled=0, reservations=10, blocked=False)
    with pytest.raises(BudgetExceeded):
        Budget(path).reserve(1, operation="menu")


def test_settlement_releases_only_confirmed_difference_and_is_idempotent(tmp_path):
    path = tmp_path / "joint.jsonl"
    budget = Budget.initialize(path)
    receipt = budget.reserve(LIMIT_MICROUSD, operation="annotate")
    usage = {"input_tokens": 20, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 1},
             "extra_provider_field": "fixture-secret"}
    with pytest.raises(BudgetError):
        budget.settle(receipt, 3, usage={})
    assert budget.status()["remaining_microusd"] == 0
    budget.settle(receipt, 37, usage=usage)
    Budget(path).settle(receipt, 37, usage=usage)
    assert budget.status()["settled"] == 1
    assert budget.status()["spent_microusd"] == 37
    assert budget.status()["remaining_microusd"] == LIMIT_MICROUSD - 37
    assert "fixture-secret" not in path.read_text()
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["type"] for e in events] == ["open", "reserve", "settle"]
    assert events[-1]["id"] == events[-2]["id"] == receipt
    assert events[-1]["usage"]["input_tokens_details"]["cached_tokens"] == 1
    with pytest.raises(BudgetError):
        budget.settle(receipt, 36, usage=usage)
    budget.reserve(LIMIT_MICROUSD - 37, operation="decision")
    assert budget.status()["remaining_microusd"] == 0


def test_crash_after_reserve_and_overbound_responses_fail_closed(tmp_path):
    path = tmp_path / "joint.jsonl"
    budget = Budget.initialize(path)
    child = "from expo_ft.subtasks.budget import Budget;import sys,os;Budget(sys.argv[1]).reserve(10,operation='menu');os._exit(42)"
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run([sys.executable, "-c", child, str(path)], cwd=root)
    assert process.returncode == 42
    assert Budget(path).status()["reserved_microusd"] == 10
    receipt = budget.reserve(4, operation="decision")
    with pytest.raises(BudgetError, match="超出预留"):
        budget.settle(receipt, 5, usage={"input_tokens": 1, "output_tokens": 1})
    assert budget.status()["blocked"] and budget.status()["remaining_microusd"] == 0
    assert budget.status()["spent_microusd"] == 5
    with pytest.raises(BudgetError):
        budget.reserve(1, operation="menu")


@pytest.mark.parametrize("damage", ["journal_missing", "head_missing", "partial_append", "truncate_line"])
def test_missing_damaged_or_truncated_ledger_cannot_be_reused(tmp_path, damage):
    path = tmp_path / "joint.jsonl"
    with pytest.raises(BudgetError):
        Budget(path)
    budget = Budget.initialize(path)
    budget.reserve(1, operation="decision")
    if damage == "journal_missing":
        path.unlink()
    elif damage == "head_missing":
        path.with_name(path.name + ".head").unlink()
    elif damage == "partial_append":
        with path.open("ab") as f:
            f.write(b"{")
    else:
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(BudgetError):
        budget.reserve(1, operation="menu")
    with pytest.raises(BudgetError):
        Budget.initialize(path)


def test_invalid_inputs_never_consume_or_release_funds(tmp_path):
    budget = Budget.initialize(tmp_path / "joint.jsonl")
    for amount in (False, 0, -1, 1.0):
        with pytest.raises(BudgetError):
            budget.reserve(amount, operation="decision")
    with pytest.raises(BudgetError):
        budget.reserve(1, operation="secret-bearing-string")
    assert budget.status()["reservations"] == 0


def ledger_id(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.sha256(stream.readline()).hexdigest()


def repeat_authorization(path):
    Budget(path).authorize_limit(15_000_000, expected_ledger_id=ledger_id(path))


def test_authorization_preserves_all_old_costs_and_pending_work(tmp_path):
    import hashlib
    path = tmp_path / "shared"
    budget = Budget.initialize(path)
    first = budget.reserve(2_300_000, operation="annotate")
    budget.settle(first, 2_296_288, usage={"input_tokens": 42, "output_tokens": 12})
    pending = budget.reserve(7_703_712, operation="decision")
    before = path.read_bytes()
    head = path.with_name(path.name + ".head")
    inode = head.stat().st_ino
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as workers:
        list(workers.map(repeat_authorization, [path]*6))
    migrated = path.read_bytes()
    assert head.stat().st_ino == inode
    assert migrated.startswith(before) and migrated[len(before):].count(b"\n") == 1
    change = json.loads(migrated[len(before):])
    assert change["previous_sha256"] == hashlib.sha256(before).hexdigest()
    assert change["from_microusd"] == 10_000_000 and change["to_microusd"] == 15_000_000
    assert budget.status() == dict(limit_microusd=15_000_000, spent_microusd=2_296_288,
          reserved_microusd=7_703_712, remaining_microusd=5_000_000, reservations=2, settled=1, blocked=False)
    budget.settle(pending, 1_000_000, usage={"input_tokens":1,"output_tokens":1})
    assert Budget.initialize(path).status()["remaining_microusd"] == 11_703_712
    budget.reserve(11_703_712, operation="menu")
    with pytest.raises(BudgetExceeded):
        budget.reserve(1, operation="menu")


def test_limit_change_only_applies_to_the_expected_account(tmp_path):
    first = Budget.initialize(tmp_path/"original")
    second = Budget.initialize(tmp_path/"other")
    identity = ledger_id(first.path)
    with pytest.raises(BudgetError):
        second.authorize_limit(15_000_000, expected_ledger_id=identity)
    for amount in (15_000_001, 10_000_000, True, 15_000_000.0):
        with pytest.raises(BudgetError):
            first.authorize_limit(amount, expected_ledger_id=identity)
    assert second.status()["limit_microusd"] == first.status()["limit_microusd"] == 10_000_000
    first.authorize_limit(15_000_000, expected_ledger_id=identity)
    migrated = first.path.read_bytes()
    first.authorize_limit(15_000_000, expected_ledger_id=identity)
    assert first.path.read_bytes() == migrated
    assert second.status()["limit_microusd"] == 10_000_000


def test_limit_change_never_unblocks_unexpected_cost(tmp_path):
    budget = Budget.initialize(tmp_path/"blocked")
    req = budget.reserve(2, operation="menu")
    with pytest.raises(BudgetError):
        budget.settle(req, 3, usage={"input_tokens":1,"output_tokens":1})
    budget.authorize_limit(15_000_000, expected_ledger_id=ledger_id(budget.path))
    assert budget.status()["blocked"] and budget.status()["remaining_microusd"] == 0
    with pytest.raises(BudgetError):
        budget.reserve(1, operation="menu")


@pytest.mark.parametrize("invalid", ["previous_sha256", "ledger_id", "historical_reservation"])
def test_limit_change_verifies_prior_ledger_and_prior_cap(tmp_path, invalid):
    import hashlib
    budget = Budget.initialize(tmp_path/"shared")
    budget.reserve(4, operation="menu")
    budget.authorize_limit(15_000_000, expected_ledger_id=ledger_id(budget.path))
    lines = budget.path.read_bytes().splitlines(keepends=True)
    def line(e):
        return (json.dumps(e, sort_keys=True, separators=(",",":"))+"\n").encode()
    change = json.loads(lines[-1])
    if invalid == "historical_reservation":
        lines[1] = line(dict(json.loads(lines[1]), bound_microusd=11_000_000))
        change["previous_sha256"] = hashlib.sha256(b"".join(lines[:-1])).hexdigest()
    else:
        change[invalid] = "0"*64
    lines[-1] = line(change)
    raw = b"".join(lines)
    budget.path.write_bytes(raw)
    budget.path.with_name(budget.path.name + ".head").write_bytes(hashlib.sha256(raw).digest())
    with pytest.raises(BudgetError):
        Budget(budget.path)


def initialize_v4_and_reserve(path):
    budget = Budget.initialize_v4(path)
    try:
        return budget.reserve(1_000_000, operation="guide")
    except BudgetExceeded:
        return None


def test_v4_concurrent_starts_share_twenty_dollars_and_never_reset_pending_costs(tmp_path):
    path = tmp_path / "shared" / "guide.jsonl"
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as workers:
        results = list(workers.map(initialize_v4_and_reserve, [path] * 24))
    receipts = {value for value in results if value}
    assert len(receipts) == 20
    budget = Budget(path)
    with pytest.raises(BudgetExceeded):
        budget.reserve(1, operation="guide")
    budget.settle(receipts.pop(), 500_000, usage={"input_tokens": 60_000, "output_tokens": 500})
    before = path.read_bytes()
    assert Budget.initialize_v4(path).status() == dict(
        limit_microusd=20_000_000, spent_microusd=500_000, reserved_microusd=19_000_000,
        remaining_microusd=500_000, settled=1, reservations=20, blocked=False)
    with pytest.raises(BudgetError):
        budget.authorize_limit(15_000_000, expected_ledger_id=ledger_id(path))
    assert path.read_bytes() == before
    assert Budget(path).status()["remaining_microusd"] == 500_000


@pytest.mark.parametrize("limit", [10_000_000, 15_000_000])
def test_v4_cannot_repurpose_legacy_ledgers(tmp_path, limit):
    path = tmp_path / "original"
    budget = Budget.initialize(path)
    if limit == 15_000_000:
        budget.authorize_limit(limit, expected_ledger_id=ledger_id(path))
    budget.reserve(1, operation="menu")
    before = path.read_bytes()
    with pytest.raises(BudgetError):
        Budget.initialize_v4(path)
    assert path.read_bytes() == before
    assert Budget(path).status()["remaining_microusd"] == limit - 1


def test_v4_rejects_relative_path_and_orphan_request_receipts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(BudgetError):
        Budget.initialize_v4("guide.jsonl")
    path = tmp_path / "guide.jsonl"
    path.with_name(path.name + ".requests").mkdir()
    with pytest.raises(BudgetError):
        Budget.initialize_v4(path)
    assert not path.exists()


@pytest.mark.parametrize("updates", [{"version": 1}, {"limit_microusd": 20_000_001},
                                     {"authorization": "another-experiment"}])
def test_v4_rejects_unauthorized_open_even_with_matching_digest(tmp_path, updates):
    import hashlib
    path = tmp_path / "guide.jsonl"
    Budget.initialize_v4(path)
    event = dict(json.loads(path.read_bytes()), **updates)
    raw = (json.dumps(event) + "\n").encode()
    path.write_bytes(raw)
    path.with_name(path.name + ".head").write_bytes(hashlib.sha256(raw).digest())
    with pytest.raises(BudgetError):
        Budget.initialize_v4(path)
