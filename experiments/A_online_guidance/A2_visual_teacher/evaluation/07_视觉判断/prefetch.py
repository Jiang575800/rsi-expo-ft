"""并行预取已完成复演的观测，不向 GPT 发出请求。只有通过哈希验证后才链接到本机画面缓存。"""
from bridge import WORK,download,poll,require,digest
from concurrent.futures import ThreadPoolExecutor
import time,os
def cache(meta):
    i=meta['init']
    target=WORK/'obs'/f'{i}.zip'
    if target.exists():return
    raw=download(f'obs/{i}.zip')
    require(digest(raw)==meta['sha'],'传输摘要不符')
    tmp=target.with_suffix('.pre')
    tmp.write_bytes(raw)
    try:
        os.link(tmp,target)
    except FileExistsError:
        require(digest(target.read_bytes())==meta['sha'],'本地摘要不符')
    finally:tmp.unlink()
    print('已核对观测',i,flush=True)

def main():
    os.umask(0o077)
    jobs={}
    with ThreadPoolExecutor(2) as pool:
        while True:
            q=poll()
            require(q['alive'] or q['s']['phase']=='complete','复演提前停止')
            todo=[m for m in reversed(q['obs']) if m['init'] not in jobs and
                  not (WORK/'obs'/str(m['init'])).with_suffix('.zip').exists()]
            for f in jobs.values():
                if f.done():f.result()
            if len(q['obs'])==30 and not todo:break
            spare=2-sum(not f.done() for f in jobs.values())
            for m in todo[:spare]:
                if m['init']>=24:jobs[m['init']]=pool.submit(cache,m)
            time.sleep(10)
        for f in jobs.values():f.result()
if __name__=='__main__':main()
