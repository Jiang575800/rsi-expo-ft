"""只读收集旧组前60局和三卡新组的时长、检查点与逐布局评估。"""
from setup import *
base=Path(__file__).resolve().parent/'evidence'
base.mkdir(exist_ok=True)
def archive(group):
    assert group in ['A','C']
    block="""
import json,re,os
r=Path("rsi-task5-online180-1229" if group=="A" else "rsi-task5-libero3-1229")
name="freeze" if group=="A" else "C"
p=r/"runs"/name
b=io.BytesIO()
records=[]
with zipfile.ZipFile(b,"w",8) as z:
 log=(r/(name+".log")).read_text(errors="replace").splitlines()
 stamps=[x for x in log if x.startswith(("阶段 ","开始评估 ","评估完成 ","已核验 ","与历史初始","预热核对")) and not (group=="A" and x.startswith("阶段 ") and int(x.split()[3])>60)]
 z.writestr("stages.log","\\n".join(stamps))
 if (p/"episodes.jsonl").is_file():
  lines=(p/"episodes.jsonl").read_bytes().splitlines()[:60 if group=="A" else 180]
  for i,line in enumerate(lines):
   try:d=json.loads(line)
   except ValueError:
    assert i==len(lines)-1
    break
   assert d["completed_episodes"]==i+1
   records.append(d)
  z.writestr("episodes.jsonl",b"\\n".join(lines[:len(records)])+b"\\n")
 for label in (["U000","U032","E060"] if group=="A" else ["U000","U032","E060","E120","E180"]):
  f=p/("eval-"+label)
  if not (f/"complete.json").exists():continue
  for k in ("qonline-base.json","qonline-expo.json","complete.json"):
   z.write(f/k,label+"/"+k)
 marks={}
 for i,d in enumerate(records):
  file=p/"checkpoints/buffers"/("%012d.pkl"%d["step"])
  if file.exists():marks[i+1]=round(file.stat().st_mtime,4)
 z.writestr("transitions.json",json.dumps(marks))
 for f in [p/"initial.json",p/"v4-host-settings.json",p/"training-summary.json",p/"accepted.json",p/"mesh.json",p/"initial-comparison.json",p/"warmup-comparison.json",*p.glob("proof-*.json"),*r.glob(name+".*.config.json")]:
  if f.is_file() and (not f.name.startswith("proof-") or int(f.stem.split("-")[-1])<=(10428 if group=="A" else 36000)):z.write(f,f.name)
data=b.getvalue()
"""
    raw=retry(lambda:download("group="+repr(group)+"\n"+block))
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert not z.testzip()
        records=[json.loads(s) for s in z.read("episodes.jsonl").splitlines() if s] if "episodes.jsonl" in z.namelist() else []
        if group=="A":assert len(records)==60
        print(group,len(records),z.read('stages.log').decode()[-780:],z.read("transitions.json")[:240])
        for name in z.namelist():
            if name.endswith('/complete.json'):
                x=json.loads(z.read(name))
                print(name,x['scores'],x['updates'])
        for i in (11,12,22,41):
            sample=records[i-1:60]
            if not sample:continue
            print('起局',i,'局数',len(sample),'更新秒/局',round(sum(x["performance"]["outer_update_seconds"] for x in sample)/len(sample),2))
        file=base/f"{group}-{len(records):03d}-{len(z.namelist())}.zip"
        if not file.exists():file.write_bytes(raw)
        print(file)
if __name__=='__main__':
    for g in sys.argv[1:]:archive(g)
