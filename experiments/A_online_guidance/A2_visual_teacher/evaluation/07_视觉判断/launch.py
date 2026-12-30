"""在本作业既有空闲卡上执行，排除重标注专卡。仅在明确授权时允许低优先级共享渲染。"""
import os,sys,time,fcntl,subprocess,json
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
BASE=Path('/trisol/output/rsi-task2-sol-1209/runtime')
CARDS={0:'__RSI_GPU_0__',1:'__RSI_GPU_1__'}
def available(i,shared=False):
    if i not in CARDS:return False
    cmd=['nvidia-smi','-i',str(i),'--format=csv,noheader,nounits']
    uuid,used,free,util=[s.strip() for s in subprocess.check_output(cmd+['--query-gpu=uuid,memory.used,memory.free,utilization.gpu'],text=True).split(',')]
    pids=subprocess.check_output(cmd+['--query-compute-apps=pid'],text=True).split()
    if uuid!=CARDS[i]:raise ValueError('卡号发生变化')
    if shared and i==1 and int(free)>8500 and int(util)<25:return True
    return not pids and int(used)<700 and int(free)>30000 and int(util)<6

def execute(gpu,work):
    assert gpu in CARDS and work in ('render','branches')
    gpu=str(gpu)
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,
       EXPO_FSDP_DEVICES='1',PATH=str(BASE/'env/bin')+':'+os.environ['PATH'],
       LD_LIBRARY_PATH=str(BASE/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
       __EGL_VENDOR_LIBRARY_FILENAMES=str(BASE/'nvidia-user/10_nvidia.json'),
       PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',
       JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
       PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(R),GUIDE_OUTPUT=str(D),RSI_RENDER_REPORT=str(D/(work+'-egl.json')))
    args=['replay.py','render'] if work=='render' else ['branches.py']
    print('开始',work,gpu,time.time(),flush=True)
    rc=subprocess.call(['nice','-n','14',str(BASE/'env/bin/python'),'-B','-u',*args],cwd=D,env=env)
    print('结束',work,rc,time.time(),flush=True)
    if rc:raise SystemExit(rc)

def run(work,shared):
    os.umask(0o077)
    assert work in ('render','branches') and (not shared or work=='render')
    guard=open(D/'exclusive.lock','a+')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if work=='render' and (D/'rendered.json').exists():return
    if work=='branches':
        assert (D/'rendered.json').is_file()
        if not json.loads((D/'decisions.json').read_bytes()):return
    print('待执行',work,'低优先级补图' if shared else '等候空卡',time.time(),flush=True)
    valid={1:0,0:0}
    while not (D/'PAUSE').exists():
        for i in valid:
            valid[i]=valid[i]+1 if available(i,shared) else 0
            if valid[i]>=(1 if shared and i==1 else 13):
                execute(i,work)
                return
        time.sleep(10)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:]==['share1'])
