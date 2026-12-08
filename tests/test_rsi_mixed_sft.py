"""混合 SFT 的窗口对齐、分组和样本边界测试。"""
from collections import Counter

import numpy as np
import pytest

from scripts.libero_v4.mixed_sft import make_plan, make_pools, read_window


def fixture():
    lengths = {"a": 8, "b": 5}
    segments = [
        dict(episode_id="a", subtask_id="CLOSE", start=1, end=4),
        dict(episode_id="a", subtask_id="PUT", start=4, end=8),
        dict(episode_id="b", subtask_id="CLOSE", start=0, end=3),
    ]
    return lengths, segments


def test_windows_include_last_valid_start_without_padding_or_crossing_boundaries():
    pools = make_pools(*fixture(), horizon=3)
    assert pools["MAIN"] == [("a", i) for i in range(6)] + [("b", 0), ("b", 1), ("b", 2)]
    assert pools["CLOSE"] == [("a", 1), ("b", 0)]
    assert pools["PUT"] == [("a", 4), ("a", 5)]


def test_every_batch_has_expected_prompts_and_reuses_only_valid_windows():
    pools = make_pools(*fixture(), horizon=3)
    plan = make_plan(pools, (4, 2, 2), steps=5, seed=42)
    assert len(plan) == 40 and plan == make_plan(pools, (4, 2, 2), steps=5, seed=42)
    assert len({(e, i) for t, e, i in plan if t == "MAIN"}) == 9
    for k in range(0, 40, 8):
        batch = plan[k:k+8]
        assert Counter(t for t, _, _ in batch) == {"MAIN": 4, "CLOSE": 2, "PUT": 2}
        assert all((e, i) in pools[t] for t, e, i in batch)


@pytest.mark.parametrize("bad", [dict(end=9), dict(start=-1), dict(start=3), dict(episode_id="unknown"),
                                 dict(subtask_id="MAIN")])
def test_rejects_out_of_bounds_short_or_mislabeled_segments(bad):
    lengths, intervals = fixture()
    intervals[0].update(bad)
    with pytest.raises(ValueError):
        make_pools(lengths, intervals, horizon=3)


def test_prompt_changes_without_shifting_archive_actions_or_images():
    a = np.arange(6, dtype=np.uint8)
    image = np.broadcast_to(a[:, None, None, None], (6, 5, 5, 3))
    arrays = dict(image=image, wrist_image=image + 20, state=np.tile(a[:, None], (1, 8)),
                  actions=np.tile(a[:-1, None], (1, 7)))
    w = read_window(arrays, 2, 3, "put the bowl on the cabinet")
    assert w["prompt"] == "put the bowl on the cabinet"
    np.testing.assert_array_equal(w["actions"][:, 0], [2, 3, 4])
    assert w["state"][0] == 2 and w["image"][0, 0, 0] == 2 and w["wrist_image"][0, 0, 0] == 22
    assert w["image"].shape == (256, 256, 3)
