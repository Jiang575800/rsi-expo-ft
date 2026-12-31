"""用合成样本验证选择、完整标签、原监督保留及复算，不连接服务器。"""
import copy
import unittest
import numpy as np
from relabel_check import policy,choice,v_schedule,delta

class Tests(unittest.TestCase):
    def sample(self):
        weights = [0.,0.,1/(1+np.e),np.e/(1+np.e)]
        x = dict(ref_q=[0.,1.,2.,3.],q=0.,top=3,gate=True,weights=weights)
        bank = {5454:dict(x,normalized=np.arange(280,dtype=np.float32).reshape(4,10,7),
                         q=np.array([0.,0.,1.,2.,3.]))}
        labels=np.zeros((2,10,7),np.float32)
        labels[0]=bank[5454]['normalized'][3]
        w=np.ones((65,10),np.float32)
        w[7,:5]=0.
        meta=dict(选择=[dict(row=5454,slot=7,D=3,selected=3,uniform=.4)],候选行数=1,门控行数=1)
        item=(w,np.array([7,0]),labels,np.array([1.,0.]),meta)
        return x,bank,[item]

    def test_select(self):
        x,_,_=self.sample()
        p=policy(x,1)
        self.assertEqual(choice(p['D'][1:],.4),3)
        self.assertEqual(choice(p['V'][1:],.4),2)
        self.assertEqual(choice(p['V'][1:],.5),3)
        self.assertEqual(choice(p['V'][1:],0),2)
        self.assertEqual(choice(p['V'][1:],np.nextafter(1.,0.)),3)
        self.assertRaises(ValueError,choice,p['D'][1:],1)

    def test_ties(self):
        x=dict(ref_q=[2.]*4,q=1.,top=0,gate=True,weights=[.25]*4)
        p=policy(x,.1)
        for m in ['U','V']:
            np.testing.assert_array_equal(p[m],p['D'])
        self.assertEqual(np.argmax(p['T']),1)
        x['q']=2.
        self.assertRaises(ValueError,policy,x,.1)

    def test_full_context(self):
        _,bank,d=self.sample()
        before=copy.deepcopy(d)
        v,stamp=v_schedule(d,bank)
        self.assertEqual(v_schedule(d,bank,stamp)[1],stamp)
        self.assertRaises(ValueError,v_schedule,d,bank,'wrong')
        np.testing.assert_array_equal(v[0][2][0],bank[5454]['normalized'][2])
        self.assertEqual(v[0][4]['选择'][0]['selected'],2)
        self.assertTrue((v[0][2][1]==0).all())
        self.assertEqual(v[0][0].sum()+5*v[0][3].sum(),650)
        for a,b in zip(before[0][:4],d[0][:4]):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(d[0][4],before[0][4])

    def test_guard(self):
        _,bank,d=self.sample()
        d[0][0][7,9]=0.
        self.assertRaises(ValueError,v_schedule,d,bank)
        _,bank,d=self.sample()
        d[0][2][0,1,0]=0.
        self.assertRaises(ValueError,v_schedule,d,bank)
        _,bank,d=self.sample()
        bank[5454]['gate']=False
        self.assertRaises(ValueError,v_schedule,d,bank)

    def test_ci(self):
        for val in (-1,-.5,0,.5,1):
            r=delta([val]*30,range(30),True)
            self.assertEqual(r['精确重采样区间'],[30*val]*2)
            self.assertEqual(r['区间'],[30*val]*2)
        self.assertRaises(ValueError,delta,[.25]*30,range(30),True)

if __name__=='__main__':
    unittest.main()
