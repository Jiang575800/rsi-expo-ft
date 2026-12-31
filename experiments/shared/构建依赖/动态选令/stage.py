"""上传并逐文件核对本次独立目录。只在原作业执行，不修改前序作业。"""
import ast,time,sys,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from link import HERE, OUT, dp, ag, upload, NAME
JOB="__RSI_JOB_PRIMARY__"
BASE="654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775"
FILES=[HERE/f for f in ("cycle.py","run1.py","dispatch.py","optimize.py","rules.py","lease.py","wire.py")]+[OUT/"plan.json"]
def manifest():
    assert dp.dl.cmd[4:7]==[JOB,"--team","__RSI_TEAM_PRIMARY__"] and NAME=="dyn10task11229"
    assert dp.ROOT=="/trisol/output/rsi-guide-single-1221/"+NAME
    for p in FILES:
        if p.suffix==".py":ast.parse(p.read_text())
    return {p.name:ag.sha(p.read_bytes()) for p in FILES}
def checked():
    m=manifest()
    assert m==json.loads((OUT/"manifest.json").read_bytes())
    return m
def send(p):
    for i in range(4):
        try:
            upload(p)
            return
        except Exception as e:
            if i==3:raise
            print("传输重试",p.name,type(e).__name__,flush=True)
            time.sleep(1+i*2)
def stage():
    m=manifest()
    ag.save(OUT/"manifest.json",m)
    with ThreadPoolExecutor(3) as t:list(t.map(send,FILES))
    send(OUT/"manifest.json")
    out=dp.remote("""m=json.loads((w/'manifest.json').read_bytes())
assert all(hashlib.sha256((w/k).read_bytes()).hexdigest()==v for k,v in m.items())
old=json.loads((w.parent/'rl1229task1/run1-init.json').read_bytes())
assert old['checkpoint']=="""+repr(BASE)+"""
print('OK10',hashlib.sha256((w/'manifest.json').read_bytes()).hexdigest(),old['checkpoint'])""")
    assert 'OK10 '+ag.sha((OUT/'manifest.json').read_bytes())+' '+BASE in out
    print("已核对云端文件和原单卡 SFT 指纹",out.strip())
if __name__=="__main__":stage()
