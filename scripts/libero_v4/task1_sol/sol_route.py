"""本轮固定的 Sol 选令接口。沿用历史 20 组对照实验的输入、输出格式与计费口径。"""
def sol_decision(self, content, menu, instructions, key):
    import http.client, json, re, time, urllib.error
    from .teacher import _choice, _cost, _object, _text, DECISION_MODEL, _OPENAI_RESPONSES
    from .budget import BudgetError
    from ._storage import digest
    from .platform_proxy import BeforeSubmission
    import base64, struct
    if len(content)!=2 or content[1].get('type')!='input_image' or len(menu)!=2 or 'MAIN' in menu:
        raise ValueError('此选令配置限定为两条子命令和一张双视角合图')
    png=base64.b64decode(content[1]['image_url'].split(',',1)[1],validate=True)
    width,height=struct.unpack('>II',png[16:24])
    if width != height*2 or height>512 or len((instructions+content[0]['text']).encode())>10000:
        raise ValueError('输入不属于本次已核定计费上界的任务')
    payload=dict(model=DECISION_MODEL,store=False,service_tier='default',max_output_tokens=512,
                 reasoning={'effort':'low'},prompt_cache_options={'mode':'explicit'},
                 input=[dict(role='user',content=[_text(instructions),*content])],
                 text=dict(format=dict(type='json_schema',name='guide',strict=True,
                                       schema=_object(subtask_id=_choice(menu)))))
    import os
    from pathlib import Path
    ctx=json.loads(content[0]['text'])
    if os.environ.get('SOL_REVIEW'):
        expected=json.loads(Path(os.environ['SOL_REVIEW']).read_text())
        assert ctx['main']==expected['main_command'] and ctx['subtasks']==expected['subtasks']
        assert all(ctx[k]==v for k,v in expected['guidance'].items())
        assert len(ctx['robot_state'])==8 and ctx['step']%5==0
        assert ctx['previous_id'] in menu or (ctx['step']==0 and ctx['previous_id'] is None)
        if ctx['previous_id']=='CLOSE':
            assert ctx['completion_conditions']['CLOSE'] in instructions
    bound=_cost(16384,512,2_000_000,10_000_000)
    for attempt in range(4):
        try:
            ticket=self._reserve(bound,'decision')
        except BeforeSubmission:
            if attempt==3: raise
            time.sleep(2**attempt)
            continue
        try:
            body=self._post_json(_OPENAI_RESPONSES,key,payload)
        except urllib.error.HTTPError as exc:
            if exc.code in (400,401,403,404,422,429):
                self.budget.settle(ticket,0,usage=dict(input_tokens=0,output_tokens=0))
            else:
                self.budget.settle_upper_bound(ticket,request_digest=digest(payload))
            if attempt==3 or exc.code not in (429,500,502,503,504): raise
            time.sleep(10*(attempt+1))
            continue
        except (OSError,http.client.HTTPException,json.JSONDecodeError):
            self.budget.settle_upper_bound(ticket,request_digest=digest(payload))
            if attempt==3: raise
            time.sleep(2**attempt)
            continue
        if not re.fullmatch(r'gpt-6\.2-sol(?:-\d{4}-\d{2}-\d{2})?',str(body.get('model'))) or body.get('service_tier') not in ('default',None):
            raise BudgetError('无法确认返回的模型与费率')
        usage=body['usage']
        actual=_cost(usage['input_tokens'],usage['output_tokens'],2_000_000,10_000_000)
        self.budget.settle(ticket,actual,usage=usage)
        parts=[p for x in body.get('output',[]) if x.get('type')=='message' for p in x.get('content',[])]
        if body.get('status')=='completed' and parts and all(p['type']=='output_text' for p in parts):
            result=json.loads(''.join(p['text'] for p in parts))
            if isinstance(result,dict) and set(result)=={'subtask_id'} and result['subtask_id'] in menu:
                record=dict(episode=ctx['episode_id'],step=ctx['step'],previous=ctx['previous_id'],
                            choice=result['subtask_id'],conditions=digest(ctx['completion_conditions']),
                            model=body['model'],effort='low',microusd=actual,request=digest(payload),
                            panel_size=[width,height],input_tokens=usage['input_tokens'],output_tokens=usage['output_tokens'])
                self.root.mkdir(parents=True,exist_ok=True)
                with (self.root/'sol-input-check.jsonl').open('a') as stream:
                    stream.write(json.dumps(record)+chr(10))
                return result
        if attempt>=1: raise ValueError('Sol 未返回合法的子任务选择')
    raise RuntimeError('选令未完成')
