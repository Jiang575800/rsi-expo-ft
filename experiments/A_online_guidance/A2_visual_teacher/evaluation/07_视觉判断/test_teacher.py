"""内存测试，不提交请求，不写到正式回执目录。"""
import tempfile,unittest,struct
from pathlib import Path
from unittest.mock import patch
from teacher import Judge,request,parse,MODEL,PROMPT, _HTTPError

def frames():
    return [b'\x89PNG\r\n\x1a\n'+b' '*8+struct.pack('>II',512,256)+bytes([i]) for i in range(5)]
def response(tag):
    return dict(model=MODEL,status='completed',reasoning={'effort':'low'},output=[
        {'type':'message','content':[dict(type='output_text',text='{"choice":"'+tag+'"}')]}])
class TestTeacher(unittest.TestCase):
    def test_images(self):
        q=request(frames())
        content=q['input'][0]['content']
        self.assertEqual(content[0]['text'],PROMPT)
        self.assertEqual(len(content),6)
        self.assertEqual([set(v) for v in content[1:]],[{'type','image_url'}]*5)
        with self.assertRaises(ValueError):request(frames()[:4])
    def test_labels(self):
        self.assertIsNone(parse(response('PUT')))
        self.assertEqual(parse(response('UNCERTAIN')),'UNCERTAIN')
        with self.assertRaises(ValueError):parse(dict(response('CLOSED'),model='other'))
        with self.assertRaises(ValueError):parse(dict(response('CLOSED'),reasoning={'effort':'high'}))
    def test_receipts(self):
        with tempfile.TemporaryDirectory() as root,patch('teacher._send',return_value=response('CLOSED')) as send:
            j=Judge(Path(root))
            for _ in range(2):self.assertEqual(j.ask(20,5,frames())['choice'],'CLOSED')
            self.assertEqual(send.call_count,1)
            with self.assertRaises(ValueError):j.ask(20,5,frames()[::-1])
            send.side_effect=_HTTPError(503)
            self.assertIsNone(j.ask(21,5,frames())['choice'])
            send.side_effect=_HTTPError(401)
            with self.assertRaises(RuntimeError):j.ask(22,5,frames())
            self.assertTrue(j.stop.is_set())
