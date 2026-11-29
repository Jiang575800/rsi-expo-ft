"""通过一个 Trisol 终端传送持久文件队列。两端只交换请求、回执和心跳。"""
import base64
import contextlib
import gzip
import json
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import sys
import tempfile
import time
import tty


CHUNK = 48 * 1024
MAX_SIZE = 97 * 1024**2


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def remote_loop(queue):
    tty.setraw(sys.stdin.fileno())
    queue.mkdir(parents=True, exist_ok=True)
    responded = {path.stem for path in (queue / "responses").glob("*.json")}
    print("RSI_STREAM_V1", flush=True)
    while True:
        raw = sys.stdin.buffer.readline(65536)
        if not raw:
            return
        heartbeat = json.loads(raw)
        heartbeat.update(time=time.time(), transport="stream")
        atomic(queue / "heartbeat.json", json.dumps(heartbeat).encode())
        deadline = time.monotonic() + 12
        last_mtime = None
        directory = queue / "requests"
        directory.mkdir(exist_ok=True)
        while True:
            if (queue / "stop").exists():
                print("STOP", flush=True)
                return
            mtime = directory.stat().st_mtime_ns
            if mtime != last_mtime:
                last_mtime = mtime
                pending = [p for p in directory.glob("*.json.gz")
                           if p.name[:-8] not in responded and re.fullmatch(r"[a-f0-9]{64}", p.name[:-8])]
                if pending:
                    break
            if time.monotonic() >= deadline:
                print("IDLE", flush=True)
                break
            time.sleep(0.1)
        if not pending:
            continue
        path = min(pending, key=lambda p: (p.stat().st_mtime_ns, p.name))
        identity = path.name[:-8]
        size = path.stat().st_size
        if not 0 < size <= MAX_SIZE:
            raise ValueError("请求大小无效")
        print("REQUEST", identity, size, flush=True)
        with path.open("rb") as f:
            while data := f.read(CHUNK):
                sys.stdout.buffer.write(base64.b64encode(data) + b"\n")
        sys.stdout.buffer.flush()
        raw = sys.stdin.buffer.readline(MAX_SIZE + 1)
        if not raw:
            return
        reply = json.loads(raw)
        if reply.get("id") != identity or len(raw) > MAX_SIZE:
            raise ValueError("回执与当前请求不符")
        target = queue / "responses" / (identity + ".json")
        if target.exists():
            if json.loads(target.read_bytes()) != reply:
                raise ValueError("回执冲突")
        else:
            atomic(target, raw)
        responded.add(identity)
        print("SAVED", identity, flush=True)


class QueueStream:
    def __init__(self, fd):
        self.fd = fd
        self.buffer = bytearray()

    def line(self, limit=1024, timeout=60):
        deadline = time.monotonic() + timeout
        while True:
            end = self.buffer.find(b"\n")
            if 0 <= end <= limit:
                line = bytes(self.buffer[:end]).rstrip(b"\r")
                del self.buffer[:end + 1]
                return line
            if len(self.buffer) > limit:
                raise ConnectionError("中继行过长")
            wait = max(0., deadline - time.monotonic())
            if not select.select([self.fd], [], [], wait)[0]:
                raise TimeoutError("中继等待超时")
            chunk = os.read(self.fd, 65536)
            if not chunk:
                raise ConnectionError("中继通道已关闭")
            self.buffer.extend(chunk)

    def send(self, data):
        raw = memoryview(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode() + b"\n")
        while raw:
            if not select.select([], [self.fd], [], 30)[1]:
                raise TimeoutError("中继发送超时")
            raw = raw[os.write(self.fd, raw[:16384]):]

    def next(self, heartbeat):
        self.send(heartbeat)
        line = self.line()
        if line == b"STOP":
            return None
        if line == b"IDLE":
            return ()
        match = re.fullmatch(rb"REQUEST ([a-f0-9]{64}) ([0-9]+)", line)
        if not match or not 0 < int(match[2]) <= MAX_SIZE:
            raise ConnectionError("中继请求头无效")
        size = int(match[2])
        body = bytearray()
        while len(body) < size:
            chunk = base64.b64decode(self.line(CHUNK * 4 // 3 + 2), validate=True)
            if len(chunk) != min(CHUNK, size - len(body)):
                raise ConnectionError("中继分片大小不匹配")
            body.extend(chunk)
        return match[1].decode(), body

    def publish(self, reply):
        self.send(reply)
        if self.line() != b"SAVED " + reply["id"].encode():
            raise ConnectionError("中继没有确认保存")


@contextlib.contextmanager
def open_stream(command, queue, environment):
    master, slave = pty.openpty()
    proc = None
    try:
        tty.setraw(slave)
        program = base64.b64encode(gzip.compress(Path(__file__).read_bytes())).decode("ascii")
        bootstrap = "import base64,gzip;exec(gzip.decompress(base64.b64decode(" + repr(program) + ")))"
        proc = subprocess.Popen([*command, "python3", "-u", "-c", bootstrap, str(queue)],
                                stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                                env=environment)
        os.close(slave)
        slave = None
        stream = QueueStream(master)
        for _ in range(20):
            if stream.line(4096, timeout=15) == b"RSI_STREAM_V1":
                break
        else:
            raise ConnectionError("Trisol 未建立中继通道")
        yield stream
    finally:
        os.close(master)
        if slave is not None:
            os.close(slave)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    remote_loop(Path(sys.argv[1]))
