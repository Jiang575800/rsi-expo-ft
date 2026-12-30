"""仅读取云端状态以及本机 API 回执数，不提交或重启任何任务。"""
from bridge import WORK, state, _read
from collections import Counter
data=state()
calls=[_read(p) for p in (WORK/'answers').glob('*/*.json') if p.parent.name!='11']
print('云端',data['s'])
print('存活',data['alive'],'训练画面',bool(data['train']),'复演完成',len(data['obs']),'新切点已跑',data['n'])
print('正式判断',len(calls),'已判到终点',len(list((WORK/'verdict').glob('*.json'))),'实际返回',Counter(c.get('actual_model') for c in calls))
print('标签',Counter(c['choice'] for c in calls),'错误',Counter(c['error'] for c in calls if c.get('error')))
