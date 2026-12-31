import unittest
from dispatch import next_command,check_episode
class TestDynamic(unittest.TestCase):
    def play(self,n,actions="",train=True):
        log=[]; current="MAIN"; rows=[]; blocks=[]
        stream=iter(actions)
        def reply(t,active):
            return dict(t=t,active=active,choice={"M":"MAIN","C":"CLOSE","P":"PUT"}[next(stream)],threads=[str(t)])
        for t in range(0,n,5):
            current=next_command(train,t,current,reply,log)
            blocks.append(dict(t=t,cmd=current))
            rows.extend(dict(cmd=current) for _ in range(min(5,n-t)))
        d=dict(mode="train" if train else "expo",n=n,decisions=log,rows=rows,blocks=blocks)
        check_episode(d)
        return d
    def test_repeat(self):
        d=self.play(96,"CCPPMCPMM")
        self.assertEqual([r["cmd"] for r in d["rows"][::10]],["MAIN","CLOSE","CLOSE","PUT","PUT","MAIN","CLOSE","PUT","MAIN","MAIN"])
    def test_over_fifty(self):
        d=self.play(99,"PPPPPPPPM")
        self.assertEqual([i["t"] for i in check_episode(d)],[10,90])
        self.assertEqual(sum(x["cmd"]=="PUT" for x in d["rows"]),80)
    def test_no_switch(self):
        d=self.play(250,"M"*24)
        self.assertEqual(len(d["decisions"]),24)
        self.assertFalse(check_episode(d))
    def test_end(self):
        for n in (1,9,10,11,20,30,49,100,150,169,249,250):
            d=self.play(n,"P"*24)
            self.assertEqual(len(d["decisions"]),(n-1)//10)
    def test_eval(self):
        d=self.play(250,train=False)
        self.assertFalse(d["decisions"])
        self.assertTrue(all(x["cmd"]=="MAIN" for x in d["rows"]))
    def test_late_main(self):
        d=self.play(250,"M"*14+"P"*6+"M"*4)
        self.assertEqual([x["t"] for x in check_episode(d)],[150,210])
    def test_missing(self):
        d=self.play(31,"PCM")
        d["decisions"].pop(0)
        with self.assertRaises(AssertionError):check_episode(d)
    def test_tamper(self):
        d=self.play(31,"PCM")
        d["rows"][12]["cmd"]="MAIN"
        with self.assertRaises(AssertionError):check_episode(d)
    def test_wrong_input(self):
        with self.assertRaises(ValueError):
            next_command(True,10,"MAIN",lambda *_:dict(t=10,active="PUT",choice="MAIN",threads=["real"]),[])
    def test_bad_choice(self):
        with self.assertRaises(ValueError):
            next_command(True,20,"MAIN",lambda *_:dict(t=20,active="MAIN",choice="WAIT",threads=["real"]),[])
