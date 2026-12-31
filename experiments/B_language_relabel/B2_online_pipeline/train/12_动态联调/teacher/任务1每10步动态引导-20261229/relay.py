"""本地常连收发，网络中断按请求摘要重新配对，重连不重复决策。"""
import base64,io,os,pty,select,sys,time,subprocess as sp,zipfile,re,tty
from link import OUT,dp,ag,upload,get
from stage import checked
import serve

class Connection:
    def __init__(self,probe=False):
        self.fd,s=pty.openpty()
        tty.setraw(s)
        self.buf=bytearray()
        cmd=dp.dl.cmd
        assert cmd[-3:]==["python3","-B","-c"]
        self.p=sp.Popen([*cmd[:4],"-i",*cmd[4:-1],dp.ROOT+"/wire.py"]+(["probe"] if probe else []),
                        stdin=s,stdout=s,stderr=s)
        os.close(s)
    def close(self):
        os.close(self.fd)
        if self.p.poll() is None:
            self.p.terminate()
            try:self.p.wait(4)
            except sp.TimeoutExpired:
                self.p.kill()
                self.p.wait()
    def send(self,b):
        v=memoryview(b+b"\n")
        while v:
            n=os.write(self.fd,v)
            assert n>0
            v=v[n:]
    def read(self):
        while True:
            at=self.buf.find(b"\n")
            if at!=-1:
                line=bytes(self.buf[:at])
                del self.buf[:at+1]
                idx=line.find(b"RSI10 ")
                if idx>=0:return line[idx+6:].strip().split()
                continue
            if len(self.buf)>12000000:raise ValueError("包超长")
            if not select.select([self.fd],[],[],75)[0]:raise TimeoutError("连接超时")
            chunk=os.read(self.fd,262144)
            if not chunk:raise EOFError()
            self.buf.extend(chunk)
def probe():
    m=checked()
    c=Connection(True)
    try:
        assert c.read()==[b"READY"]
        c.send(b"CHECK 10")
        assert c.read()==[b"OK",m["plan.json"].encode()]
        print("双向连接与云端规划摘要通过",flush=True)
    finally:c.close()

def receive(name,h,encoded):
    assert re.fullmatch(r"g\d{2}-\d{2,3}\.zip|r\d{2}\.zip",name)
    path=OUT/name
    raw=base64.b64decode(encoded,validate=True)
    assert ag.sha(raw)==h
    with zipfile.ZipFile(io.BytesIO(raw)) as z:assert z.testzip() is None
    if not path.exists():
        tmp=path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.rename(path)
    assert ag.sha(path.read_bytes())==h
    return path

def session():
    c=Connection()
    pending=None
    try:
        while True:
            if (OUT/"STOP").exists():raise InterruptedError()
            msg=c.read()
            cmd=msg[0]
            if cmd==b"WAIT":
                print("正在训练",msg[1].decode(),msg[2].decode(),flush=True)
            elif cmd==b"ASK":
                p=receive(msg[1].decode(),msg[2].decode(),msg[3])
                ans=serve.decide(p).read_bytes()
                pending=[b"SAVED",p.stem.encode(),ag.sha(ans).encode()]
                c.send(b"REPLY "+msg[2]+b" "+base64.b64encode(ans))
            elif cmd==b"SAVED":
                assert msg==pending
                pending=None
                print(time.strftime("%F %T"),"已回传",msg[1].decode(),flush=True)
            elif cmd in (b"STOP",b"TRAINED",b"FAILED"):return cmd.decode()
            else:raise ValueError("未知回执")
    finally:c.close()

def fallback():
    # CLI 交互连接中断时，用原有逐请求传输接口继续同一训练进程。
    raw=dp.remote("""for i in range(25):
 if (w/'trained.json').exists():print('WAIT10 trained');break
 todo=sorted(p.name for pat in ['g??-*.zip','r??.zip'] for p in w.glob(pat) if not (w/('answer-'+p.stem+'.json')).exists())
 if todo:print('WAIT10',todo[0]);break
 time.sleep(.5)
else:print('WAIT10 wait')""")
    name=next(x[7:] for x in raw.splitlines() if x.startswith('WAIT10 '))
    if name not in ('trained','wait'):
        upload(serve.decide(get(name)))
        print("短连接回传",name,flush=True)
    return name

if __name__=="__main__":probe()
