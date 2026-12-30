"""本机离线检查。教师测试只使用原始回执，不请求新推理。"""
from settings import *
import io,unittest,tempfile,zipfile,base64,subprocess,ast
from night import next_pair,INITIAL
import build,verify
class Tests(unittest.TestCase):
    def test_immutable(self):
        b=build.build()
        with zipfile.ZipFile(io.BytesIO(b)) as archive:
            self.assertEqual(sha(archive.read('manifest.json')), '3b7d3750d35eb8306bf08c01584a59238a22e83fa7d4531b4e38d62a3f18c907')
        self.assertEqual(sha((BASE/'bundle/plan.json').read_bytes()),PLAN)
        self.assertNotIn('hr1229',(BASE/'bundle/lease.py').read_text())
    def test_launch(self):
        self.assertEqual(INITIAL,{'dyn621on':0,'dyn621off':1,'dyn622on':2})
        self.assertEqual(args('dyn621on'),(621,True))
        self.assertEqual(args('dyn621off'),(621,False))
        self.assertRaises(AssertionError,args,'../dyn621off')
    def test_snippets(self):
        for p in BASE.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
        for p in (BASE/'bundle').glob('*.py'):compile(p.read_bytes(),str(p),'exec')
        with zipfile.ZipFile(str(Path(__file__).resolve().parents[2]/'config.zip')) as z:
            data=z.read('rsi-guide-single-1221/v1/rsi_single.py')
            t=ast.parse(data)
            values={a.targets[0].id:ast.literal_eval(a.value) for a in t.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id in ('MODULES','SOURCES','WEIGHTS','MANIFEST')}
            self.assertEqual(values['WEIGHTS'],SFT)
            for tag,prefix in (('SOURCES','rsi-next-task5-prep-1210/mixed-sft-holdout-30/code/'),('MODULES','rsi-task1-zero-api-1213/后续阶段/')):
                for f,h in values[tag].items():self.assertEqual(sha(z.read(prefix+f)),h)
            self.assertEqual(sha(z.read('rsi-holdout-1212/task1.json')),values['MANIFEST'])
            self.assertEqual(len(json.loads(z.read('rsi-holdout-1212/receipt.json'))['leaves']),71)
    def test_migration(self):
        import worker
        with tempfile.TemporaryDirectory(dir=BASE) as td:
            root=Path(td)/'runs'
            out,ag,serve,relay=worker.configure('dyn621on',root)
            ag.LIMIT=0
            for t in (10,20,30,40,50):
                src=W1/f'g01-{t}.zip'
                p=relay.receive(src.name,sha(src.read_bytes()),base64.b64encode(src.read_bytes()))
                a=serve.decide(p)
                self.assertEqual(a.read_bytes(),(W1/a.name).read_bytes())
                self.assertEqual(a,serve.decide(p))
                self.assertRaises(AssertionError,relay.receive,p.name,'0'*64,base64.b64encode(src.read_bytes()))
            self.assertEqual(len(list((out/'shared').glob('*.json'))),5)
            src=W1/'r01.zip'
            p=relay.receive(src.name,sha(src.read_bytes()),base64.b64encode(src.read_bytes()))
            a=serve.decide(p)
            self.assertEqual(a.read_bytes(),(W1/a.name).read_bytes())
            self.assertFalse((out/'codex_requests.jsonl').exists())
            self.assertFalse((root/'teacher-rate.json').exists())
    def test_queue(self):
        def arm(gpu,on,ended,stamp=END-21000):
            return dict(spec=dict(started=stamp,gpu=gpu,on=on),done=ended,finished=stamp+8400)
        arms={'dyn621on':arm(0,True,False),'dyn621off':arm(1,False,False),'dyn622on':arm(2,True,False)}
        self.assertFalse(next_pair(arms,END-20000))
        arms['dyn621off']['done']=True
        self.assertEqual(next_pair(arms,END-13000),[('dyn622off',1,'dyn621off')])
        arms['dyn622off']=arm(1,False,False,END-12900)
        arms['dyn621on']['done']=True
        self.assertFalse(next_pair(arms,END-11800))
        arms['dyn622on']['done']=True
        self.assertFalse(next_pair(arms,END-2000))
        self.assertEqual(next_pair(arms,END-11200),[('dyn623on',0,'dyn621on'),('dyn623off',2,'dyn622on')])
        self.assertFalse(next_pair(arms,END+10))
        from night import release_now
        self.assertFalse(next_pair(arms,END-11200,True))
        self.assertFalse(next_pair(arms,END-11200,False,{'dyn621on'}))
        for a in arms.values():a['next']=False
        self.assertEqual(release_now(arms,set(arms)),['dyn621off','dyn621on','dyn622on'])
        del arms['dyn622off']
        self.assertFalse(release_now(arms,set(arms)))
        self.assertEqual(next_pair(arms,END-11200,True,{'dyn621off'})[0][0],'dyn622off')
    def test_success(self):
        import numpy as np
        from success import preserve_success
        with tempfile.TemporaryDirectory(dir=BASE) as td:
            # 纯单元测试，临时输入仅用于覆盖窗口和原始值无损检查。
            p=Path(td)/'train-01.json'
            obs=[dict(state=np.full(8,i,dtype=np.float32),image=np.full((256,256,3),i,dtype=np.uint8),wrist_image=np.full((256,256,3),2*i,dtype=np.uint8)) for i in range(19)]
            tr=dict(e=1,i=2,n=19,version=6,seed=622,start='0'*64,mode='train',success=True,rows=[dict(action=[i*.01]*7,cmd='CLOSE' if i<6 else 'PUT',state=str(i).zfill(64)) for i in range(19)])
            p.write_bytes(pack(tr))
            preserve_success(dict(tr,success=False),obs,p)
            f=p.parent/'qsuccess-01.npz'
            self.assertFalse(f.exists())
            preserve_success(tr,obs,p)
            with np.load(f,allow_pickle=False) as z:
                self.assertEqual(z['t'].tolist(),[0,5])
                self.assertEqual(z['image'][1,0,0,0],5)
                self.assertEqual(z['wrist_image'][1,0,0,0],10)
                self.assertEqual(z['fingerprint'][1],tr['rows'][4]['state'])
                self.assertEqual(z['cmd'][1,:2].tolist(),['CLOSE','PUT'])
                self.assertEqual(z['source'].item(),sha(p.read_bytes()))
                self.assertEqual(z['actions'].shape,(2,10,7))
    def test_prior(self):
        verify.prior()
        self.assertEqual(read(BASE/'prior621-receipt.json')['success'],dict(vla=32,expo=25))
if __name__=='__main__':unittest.main()
