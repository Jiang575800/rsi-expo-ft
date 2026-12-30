"""无 GPU 回归。将 expo-ft-v4 根目录加入 PYTHONPATH 后运行 python -B test_prepare5.py。"""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import prepare5
import sft5


class Dataset:
    """h5py 的切片返回独立的数组，非 NumPy 视图。"""
    def __init__(self, arr):
        self.data = arr

    def __getitem__(self, key):
        return self.data[key].copy()


class Group(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.attrs = {}

    def create_group(self, name):
        self[name] = Group()
        return self[name]

    def create_dataset(self, name, data):
        self[name] = data.copy()


class PrefixTest(unittest.TestCase):
    def test_first_joint(self):
        # 开头抽屉关闭，中途入屉又掉出。要求第一次同时成功，不使用两个独立首达时刻之和。
        trace = [(False, True)] * 10 + [(True, False), (False, True), (True, True)]
        self.assertEqual(prepare5.first_hits(trace), {"5S": 10, "5L": 12})
        with self.assertRaises(ValueError):
            prepare5.first_hits(trace[:-1])
        with self.assertRaises(ValueError):
            prepare5.first_hits([(True, True)])

    def test_action_alignment(self):
        src = Group(actions=np.arange(20), obs=Group(index=np.arange(1, 21)),
                    rewards=Dataset(np.eye(1, 20, k=19)[0]), dones=Dataset(np.eye(1, 20, k=19)[0]))
        dst = Group()
        prepare5.copy_demo(src, dst, 11)
        np.testing.assert_array_equal(dst["actions"][1:], dst["obs"]["index"][:-1])
        np.testing.assert_array_equal(dst["actions"][1:], np.arange(1, 11))
        for name in ("rewards", "dones"):
            np.testing.assert_array_equal(dst[name], [0] * 10 + [1])
            np.testing.assert_array_equal(src[name][:], [0] * 19 + [1])

    def test_windows(self):
        # 使用同一批原始状态经谓词核验的真实长度，以微型图片代替源图。
        short = [103, 128, 115, 111, 141, 102, 126, 118, 104, 121, 102, 112, 106, 111, 110,
                 139, 92, 105, 119, 116, 121, 115, 115, 102, 112, 107, 149, 114, 108, 109]
        long = [156, 183, 170, 159, 190, 162, 177, 171, 162, 174, 164, 172, 160, 174, 161,
                195, 149, 154, 170, 168, 178, 167, 177, 148, 166, 173, 199, 172, 151, 167]
        records = [dict(demo_id=i, steps={"5S": short[i], "5L": long[i]}) for i in prepare5.IDS]
        receipt = dict(horizon=10, records=records, demo_ids=prepare5.IDS, source_sha256=prepare5.EXPECTED,
                       menu=prepare5.MENU, files={"5S.hdf5": "abc", "5L.hdf5": "abc"})
        img = np.zeros((2, 2, 3), dtype=np.uint8)

        def examples(path, prompt, demo_ids):
            for i in demo_ids:
                yield [dict(actions=np.full(7, t), observations=dict(
                    image=img, wrist_image=img, state=np.full(8, t), prompt=prompt))
                       for t in range(records[i]["steps"][path.stem])]

        with patch.object(sft5, "read_json", return_value=receipt), patch.object(sft5, "sha", return_value="abc"), \
                patch.object(sft5, "iter_demo_episodes", examples), patch.object(sft5.mix, "TAGS", sft5.TAGS):
            dataset = sft5.PairedWindows(Path("."))
            self.assertEqual(len(dataset), 8000)
            self.assertEqual(dataset.summary["available"], {"5S": 3163, "5L": 4799})
            self.assertEqual(dataset.summary["draws"], {"5S": 4000, "5L": 4000})
            for batch in range(1000):
                tags = [tag for tag, _, _ in dataset.plan[8*batch:8*batch+8]]
                self.assertEqual(tags.count("5L"), 4)
                self.assertEqual(tags.count("5S"), 4)
            for k, (tag, j, start) in enumerate(dataset.plan):
                self.assertLessEqual(start + 10, records[j]["steps"][tag])
                if k < 8:
                    item = dataset[k]
                    self.assertEqual(item["prompt"], prepare5.MENU[tag])
                    np.testing.assert_array_equal(item["actions"][:, 0], np.arange(start, start + 10))
                    self.assertEqual(item["state"][0], start)


if __name__ == "__main__":
    unittest.main()
