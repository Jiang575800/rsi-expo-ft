"""旧 20 美元账本只走原有预留和结算流程。新增 15 美元独立记账，余额不可共用两次。"""
from pathlib import Path
from .budget import Budget as Old, BudgetError, BudgetExceeded
from .supplement import Budget as New, BudgetError as NewError, BudgetExceeded as NewExceeded
import os
class JointBudget:
    def __init__(self,path):
        self.old=Old(path)
        self.path=self.old.path
        self.extra=New(os.environ['SOL_SUPPLEMENT'])
        self.inflight={}
        self.old_cache=None
        assert self.status()['limit_microusd']==35000000
    def status(self):
        stat=self.path.stat()
        stamp=(stat.st_size,stat.st_mtime_ns)
        if self.old_cache is None or self.old_cache[0]!=stamp:
            self.old_cache=(stamp,self.old.status())
        x=self.old_cache[1]
        y=self.extra.status()
        out={k:x[k]+y[k] for k in x}
        out['blocked']=x['blocked'] or y['blocked']
        if out['blocked']:out['remaining_microusd']=0
        return out
    def reserve(self,bound,*,operation):
        if self.status()['blocked']:raise BudgetError('总账已暂停')
        try:
            b=self.extra
            key=b.reserve(bound,operation=operation)
        except NewExceeded:
            b=self.old
            key=b.reserve(bound,operation=operation)
        except NewError as exc:
            raise BudgetError('补充账本预留错误') from exc
        self.inflight[key]=b
        return key
    def settle(self,ticket,actual,*,usage):
        try:self.inflight[ticket].settle(ticket,actual,usage=usage)
        except NewError as exc:raise BudgetError('补充账本结算错误') from exc
        del self.inflight[ticket]
    def settle_upper_bound(self,ticket,*,request_digest):
        try:self.inflight[ticket].settle_upper_bound(ticket,request_digest=request_digest)
        except NewError as exc:raise BudgetError('补充账本上界结算错误') from exc
        del self.inflight[ticket]
