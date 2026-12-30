"""核对任务 1 官方环境和迁移前后的每一个权重张量。"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import sys
import time
import urllib.request

import numpy as np
import orbax.checkpoint as ocp
from flax.traverse_util import flatten_dict, unflatten_dict
from openpi.models.model import restore_params
from scripts.libero_v3.run import checkpoint_sha256

ROOT = Path('/trisol/output/rsi-holdout-1212')
PRIOR = ROOT.parent / 'rsi-task2-sol-1209'
TASK5 = ROOT.parent / 'rsi-next-task5-prep-1210'
TRANSFER = ROOT / 'task1-transfer'
TRANSFER.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def assets():
    task, = read(ROOT / 'task1-original.json')['tasks']
    ref, = read(TASK5 / 'baseline-180/task.json')['tasks']
    assert task['id'] == 'libero90_task_1' and task['test_init_ids'] == list(range(20,50))
    for key in ('fsdp_devices','render_gpu','infer_gpu'):
        task[key] = ref[key]
    basename = Path(task['demo_path']).name
    stem = basename.removesuffix('_demo.hdf5')
    source = PRIOR / 'assets/libero/libero/libero'
    assert sha(source / 'bddl_files/libero_90' / (stem+'.bddl')) == task['bddl_sha256']
    assert sha(source / 'init_files/libero_90' / (stem+'.pruned_init')) == task['init_sha256']
    demo = TRANSFER / basename
    revision = 'f13aa24a3da8c43c7225569f28c562979fa0e35a'
    dataset = 'yifengzhu-hf/LIBERO-datasets'
    prefix = 'https://huggingface.co'
    if not demo.is_file():
        api = f'{prefix}/api/datasets/{dataset}/tree/{revision}/libero_90'
        with urllib.request.urlopen(api,timeout=45) as response:
            listing = json.load(response)
        item, = [r for r in listing if r['path'] == f'libero_90/{basename}']
        assert item['lfs']['oid'] == task['demo_sha256']
        spec = importlib.util.spec_from_file_location('rsi_download', PRIOR/'assets.py')
        downloader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(downloader)
        downloader.download(f'{prefix}/datasets/{dataset}/resolve/{revision}/{item["path"]}?download=true',
                            demo,size=item['size'],checksum=task['demo_sha256'])
    assert sha(demo) == task['demo_sha256']
    task['demo_path'] = str(demo)
    save(ROOT / 'task1.json',{'tasks':[task]})
    print('场景、固定初态和示范摘要通过',flush=True)


def weights():
    receipt = read(ROOT/'receipt.json')
    assert receipt['original'] == '15a5508a867eaae4882ef21db7ac2deffaf127df342a99ae813dbf89cae3d800'
    bundle=TRANSFER/'lora.npz'
    for _ in range(180):
        if bundle.is_file():
            break
        time.sleep(3)
    assert sha(bundle)==receipt['bundle']
    originals=receipt['leaves']
    with np.load(bundle,allow_pickle=False) as data:
        learned={key:data[key] for key in data.files}
    assert len(learned)==20 and all('lora' in k for k in learned)
    base=flatten_dict(restore_params(PRIOR/'assets/official/params',restore_type=np.ndarray),sep='/')
    restored={}
    for key, meta in originals.items():
        arr=learned[key] if key in learned else base[key].astype(meta['dtype'],copy=False)
        assert arr.shape==tuple(meta['shape']) and str(arr.dtype)==meta['dtype'],key
        assert hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()==meta['sha256'],key
        restored[key]=arr
    assert len(restored)==71
    output=TRANSFER/'params'
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(output,ocp.args.PyTreeSave({'params':unflatten_dict(restored,sep='/')}))
    del restored,base,learned
    loaded=flatten_dict(restore_params(output,restore_type=np.ndarray),sep='/')
    assert set(loaded)==set(originals)
    for key, v in loaded.items():
        assert hashlib.sha256(np.ascontiguousarray(v)).hexdigest()==originals[key]['sha256'], key
    proof={'原始检查点SHA256':receipt['original'],'原始张量逐项一致':len(loaded),
           '重建检查点SHA256':checkpoint_sha256(output),'迁移方式':'迁移 20 个 LoRA 张量，并与同源冻结参数重建。重读对比 71 个源张量摘要。'}
    save(TRANSFER/'tensor-verification.json',proof)
    print(json.dumps(proof,ensure_ascii=False),flush=True)


if __name__=='__main__':
    print(datetime.now(timezone.utc).isoformat(),flush=True)
    for name in sys.argv[1:]:
        {'assets':assets,'weights':weights}[name]()
