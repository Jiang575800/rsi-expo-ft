"""隔离验证关机恢复、历史追补与巡检重试。全部使用临时目录和模拟进程。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mac_resume as mac
import server_watch as watch
import sync_progress as s


class OfflineSync(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)
        self.enterContext(patch.object(s, "CACHE", self.tmp))
        self.enterContext(patch.object(s, "guard"))
        self.old = "实时进度｜已同步"
        self.new = "实时进度｜完成补同步"
        (self.tmp / "last.txt").write_text(self.old)
        self.doc = {
            "revision_id": 10,
            "content": "甲" * 110
            + '<p id="a">'
            + self.old
            + '</p><p id="b">本轮记录｜测试</p>'
            + "乙" * 150,
        }
        self.enterContext(patch.object(s, "read", side_effect=lambda: self.doc.copy()))

    def test_pending_success_and_human_edit(self):
        def submit(*args, data):
            if "--dry-run" in args:
                return {"ok": True, "dry_run": True}
            self.doc["content"] = self.doc["content"].replace(self.old, self.new)
            raise InterruptedError()

        with (
            patch.object(s, "lark", side_effect=submit),
            patch.object(s, "read", side_effect=ConnectionError()),
            self.assertRaises(ConnectionError),
        ):
            s.patch(self.doc, "block_replace", "<p>" + self.new + "</p>", [self.new])
        self.assertEqual((self.tmp / "last.txt").read_text(), self.old)
        s.validate_original(self.doc)
        self.assertEqual((self.tmp / "last.txt").read_text(), self.new)
        self.doc["content"] = self.doc["content"].replace(
            self.new, self.new + "人工补充"
        )
        with self.assertRaises(ValueError):
            s.validate_original(self.doc)

    def test_backlog_restarts_after_partial_batch(self):
        items = [(i, f"【记录{i}】", str(i)) for i in range(30, -1, -1)]
        sizes = []

        def submit(*args, data):
            if "--dry-run" in args:
                return {"ok": True, "dry_run": True}
            sizes.append(data.count("<b>"))
            m = s.match(self.doc, "本轮记录｜")
            src = self.doc["content"]
            self.doc["content"] = src[: m.end()] + data + src[m.end() :]
            self.doc["revision_id"] += 1
            if len(sizes) == 1:
                raise KeyboardInterrupt()
            return {"ok": True}

        with (
            patch.object(s, "lark", side_effect=submit),
            patch.object(s, "make_items", return_value=items),
            patch.object(s, "status", return_value=self.old),
        ):
            with self.assertRaises(KeyboardInterrupt):
                s.sync({})
            s.sync({})
            s.sync({})
        self.assertEqual(sizes, [12, 12, 7])
        seq = [self.doc["content"].index(tag) for _, tag, _ in items]
        self.assertEqual(sorted(seq), seq)
        self.assertTrue(all(self.doc["content"].count(tag) == 1 for _, tag, _ in items))

    def test_late_login_waits_for_verified_end(self):
        z = dict(
            alive=False,
            expired=True,
            state={"stage": "截止"},
            watchdog={"action": "closing"},
            utc=s.STOP + 7200,
            notices=[{"label": "本轮收尾"}],
        )
        self.assertFalse(mac.final_ready(z))
        z["watchdog"]["action"] = "final"
        self.assertTrue(mac.final_ready(z))
        z["alive"] = True
        self.assertFalse(mac.final_ready(z))
        z["alive"] = False
        z["notices"] = []
        self.assertFalse(mac.final_ready(z))

    def test_final_login_without_live_network(self):
        z = dict(
            alive=False,
            expired=True,
            state={"stage": "截止"},
            watchdog={"action": "final"},
            utc=s.STOP + 7200,
            notices=[{"label": "本轮收尾"}],
        )
        with (
            patch.object(mac, "BASE", self.tmp),
            patch.object(mac, "DONE", self.tmp / "done.json"),
            patch.object(mac, "retire") as retire,
            patch.object(s, "status", return_value=self.old),
            patch.object(s, "make_items", return_value=[]),
            patch.object(s, "fetch", side_effect=[ConnectionError(), z]),
        ):
            with self.assertRaises(ConnectionError):
                mac.run()
            self.assertFalse(mac.DONE.exists())
            retire.assert_not_called()
            mac.run()
            self.assertEqual(json.loads(mac.DONE.read_text())["utc"], z["utc"])
            retire.assert_called_once()


class Recovery(unittest.TestCase):
    def test_recheck_before_recovery(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            current = {"stage": "出错", "run": "E9_42_520"}
            (root / "status.json").write_text(json.dumps(current))
            history = {"counts": {}, "absent": None}
            with (
                patch.object(watch, "R", root),
                patch.object(watch, "D", root),
                patch.object(watch, "verify_all") as verify,
                patch.object(watch, "inventory", return_value=([], [])) as inv,
                patch.object(watch, "locked", return_value=False),
                patch.object(watch, "gpu_info", return_value=([], [])) as gpu,
                patch.object(watch, "stop_request", return_value=False) as stop,
                patch.object(watch.c, "END", watch.time.time() + 6000),
                patch.object(watch.subprocess, "Popen") as launch,
            ):
                launch.return_value.pid = 99

                def go():
                    return watch.start_again(current, history, current["run"])

                inv.return_value = ([], [998])
                self.assertEqual(go(), "unsafe")
                inv.return_value = ([], [])
                gpu.return_value = ([998], [])
                self.assertEqual(go(), "unsafe")
                gpu.return_value = ([], [])
                stop.return_value = True
                self.assertEqual(go(), "unsafe")
                stop.return_value = False
                verify.side_effect = AssertionError()
                with self.assertRaises(AssertionError):
                    go()
                launch.assert_not_called()
                verify.side_effect = None
                self.assertEqual(go(), "restart")
                self.assertEqual(
                    launch.call_args.args[0], ["bash", str(root / "start.sh")]
                )
                self.assertEqual(
                    json.loads((root / "恢复次数.json").read_text())["counts"],
                    {current["run"]: 1},
                )
                launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
