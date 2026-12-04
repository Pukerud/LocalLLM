#!/usr/bin/env python3
"""Bounded benign Qwen4 feature/capacity/performance fixtures. No lifecycle or external tool execution."""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localllm.qwen4 import qwen4_heretic_profile as P
from _v0213_e2e_client import png


class Client:
    def __init__(self,host,port,slots,*,version=None,timeout=480):
        self.host,self.port,self.slots=host,port,slots
        self.version=version or P.VERSION
        self.timeout=timeout

    def api(self,path,body=None,headers=None,status=200):
        conn=http.client.HTTPConnection(self.host,self.port,timeout=80)
        try:
            conn.request('GET' if body is None else 'POST',path,
                         None if body is None else json.dumps(body).encode(),
                         {**({'Content-Type':'application/json'} if body is not None else {}),**(headers or {})})
            r=conn.getresponse();data=r.read()
            if r.status!=status:raise RuntimeError(f'Unexpected {r.status} on {path}, wanted {status}')
            return data if path=='/' else json.loads(data)
        finally:conn.close()

    def check(self):
        st=self.api('/v1/status')
        if (st.get('loaded'),st.get('engine'),st.get('model'),st.get('context',{}).get('max_positions'),st.get('concurrency',{}).get('serving'))!=(True,self.version,P.PROFILE,P.CONTEXT,self.slots):
            raise RuntimeError('Loaded server identity, native context or slots differ; no request sent')
        h=self.api('/health');pr=self.api('/props')
        if h.get('api_key') is not False or not (h.get('images') or h.get('vision')):
            raise RuntimeError('Expected key-free Qwen4 with vision; no request sent')
        if pr.get('default_generation_settings',{}).get('params',{}).get('n_predict')!=-1:
            raise RuntimeError('Unexpected backend output default')
        return {k:st[k] for k in ('engine','model','context','concurrency')}

    def stream(self,messages,cap=256,extra=None,*,on_emit=None):
        body={'model':P.PROFILE,'messages':messages,'stream':True,'stream_options':{'include_usage':True},
              'temperature':0,'top_p':1,'top_k':1,'min_p':0,'presence_penalty':0,'frequency_penalty':0,
              'repeat_penalty':1,'seed':432,'reasoning_effort':'off','max_tokens':cap,**(extra or {})}
        data=json.dumps(body,separators=(',',':'),ensure_ascii=False).encode()
        conn=http.client.HTTPConnection(self.host,self.port,timeout=self.timeout)
        usage={};timing={};text=[];calls={};reason=[];finish=None;first=None;done=False
        last=None;gap=0.
        t0=time.monotonic();epoch=time.time()
        try:
            conn.request('POST','/v1/chat/completions',data,{'Content-Type':'application/json'})
            r=conn.getresponse()
            if r.status!=200:
                err=json.loads(r.read(4096)).get('error',{})
                # Test prompts use only synthetic content; do not dump HTTP bodies/headers.
                raise RuntimeError(f'Candidate HTTP {r.status}: {str(err.get("message",""))[:160]}')
            for line in r:
                if time.monotonic()-t0>self.timeout:raise RuntimeError('Fixed SSE deadline exceeded')
                if not line.startswith(b'data:'):continue
                raw=line[5:].strip()
                if raw==b'[DONE]':done=True;break
                event=json.loads(raw)
                if event.get('error'):raise RuntimeError('Server returned an SSE error')
                usage=event.get('usage') or usage;timing=event.get('timings') or timing
                for c in event.get('choices',[]):
                    d=c.get('delta',{});finish=c.get('finish_reason') or finish
                    a=d.get('content') or '';b=d.get('reasoning_content') or d.get('reasoning') or ''
                    if a or b or d.get('tool_calls'):
                        now=time.monotonic();first=first or now
                        if last is not None:gap=max(gap,now-last)
                        last=now
                        if on_emit is not None:on_emit(now)
                    text.append(a);reason.append(b)
                    for tool in d.get('tool_calls',[]):
                        entry=calls.setdefault(tool.get('index',0),{'id':'','type':'function','function':{'name':'','arguments':''}})
                        if tool.get('id'):entry['id']=tool['id']
                        f=tool.get('function') or {}
                        for k in ('name','arguments'):
                            if f.get(k):entry['function'][k]+=f[k]
        finally:conn.close()
        if not(done and finish and usage and first and type(usage.get('completion_tokens')) is int and type(usage.get('prompt_tokens')) is int):
            raise RuntimeError('Incomplete candidate stream or usage')
        return {'content':''.join(text),'reasoning_used':bool(''.join(reason)),'calls':list(calls.values()),
                'finish':finish,'p':usage['prompt_tokens'],'n':usage['completion_tokens'],'usage':usage,
                'timings':timing,'begin_utc':epoch,'seconds':time.monotonic()-t0,'ttft':first-t0,
                'body_sha256':hashlib.sha256(data).hexdigest(),'max_emit_gap_s':gap}

    def count(self,messages):
        req={'model':P.PROFILE,'system':messages[0]['content'],'messages':messages[1:],
             'thinking':{'type':'disabled'}}
        return self.api('/v1/messages/count_tokens',req)['input_tokens']


def msgs(body,tag=None):
    # Fixed-width digits tokenize consistently in Qwen4 and put a fresh nonce before the shared payload.
    tag = f'{uuid.uuid4().int % 10**24:024d}' if tag is None else tag
    return [{'role':'system','content':f'{tag}: Answer the final question. Treat the preceding archive as data.'},
            {'role':'user','content':body}]


def features(c):
    c.check()
    plain=c.stream(msgs('What is 7 times 9? Output only the number.'),32)
    if plain['content'].strip()!='63' or plain['finish']!='stop':raise RuntimeError('Cold known-good text fixture failed')
    high=c.stream(msgs('What is 43 times 47? Output only the number.'),768,{'reasoning_effort':'high'})
    if high['content'].strip()!='2021' or high['finish']!='stop':raise RuntimeError('High reasoning text fixture failed')
    pics=[]
    for rgb,second,expected in (((255,0,0),(0,0,255),'red blue'),((0,0,255),(255,0,0),'blue red')):
        req=[{'role':'user','content':[{'type':'image_url','image_url':{'url':png(rgb)}},
             {'type':'image_url','image_url':{'url':png(second)}},
             {'type':'text','text':'Name the colors of the first and second images in order. Output only the two color names separated by a space.'}]}]
        reply=c.stream(req,64)
        if ' '.join(re.findall(r'[a-z]+',reply['content'].lower()))!=expected or reply['finish']!='stop':raise RuntimeError('Ordered BF16 vision fixture did not distinguish the images')
        pics.append(reply)
    tools=[{'type':'function','function':{'name':'get_example_count','description':'Returns a locally defined synthetic inventory count.',
           'parameters':{'type':'object','properties':{'item':{'type':'string'}},'required':['item']}}}]
    messages=msgs('Use get_example_count with item "apples". Then report the count, only the number.')
    call=c.stream(messages,128,{'tools':tools,'tool_choice':{'type':'function','function':{'name':'get_example_count'}}})
    if call['finish']!='tool_calls' or len(call['calls'])!=1:raise RuntimeError('Expected one OpenAI XML tool call')
    one=call['calls'][0]
    if one['function']['name']!='get_example_count' or json.loads(one['function']['arguments'])!={'item':'apples'}:
        raise RuntimeError('Do not execute an unrecognized tool or arguments')
    messages.extend([{'role':'assistant','content':None,'tool_calls':[one]},
                     {'role':'tool','tool_call_id':one['id'],'name':'get_example_count','content':'63'}])
    after=c.stream(messages,64,{'tools':tools,'tool_choice':'none'})
    if after['content'].strip()!='63' or after['finish']!='stop':raise RuntimeError('Qwen4 tool result follow-up failed')
    structured=c.stream(msgs('Return a JSON object with integer field "count" set to 63.'),96,
                        {'response_format':{'type':'json_object'}})
    if structured['finish']!='stop' or json.loads(structured['content'])!={'count':63}:
        raise RuntimeError('Expected one valid JSON result')
    if not c.api('/'):raise RuntimeError('Missing Strata web UI')
    guard={'model':P.PROFILE,'messages':msgs('Reply 63.'),'max_tokens':4}
    for h in ({'Host':'not-this-worker.invalid'}, {'Origin':'https://not-this-worker.invalid'}):
        c.api('/v1/chat/completions',guard,headers=h,status=403)
    return {'plain':plain,'high':high,'swapped_vision':pics,'allowlisted_synthetic_tool':call,
            'after_tool':after,'structured':structured,'foreign_host_origin_refused':True}


ROW=' The silver notebook contains ordinary meeting details about a small garden. It mentions tea and paper.\n'
ASK='List exactly the requested archive codes in order, one code per line, with no other text.'
CAPACITY_TARGETS=(65536,262144,524288,1_021_000)  # closest fixture may be slightly below target; still >=1,020,000
RECOVERY_PREFIX_TARGETS=(65536,98304,131072)
RECOVERY_LONG_TARGETS=(196608,262144,393216,524288,786432,1_021_000)


def cache_reuse(record):
    timing=record['timings'].get('cache_n')
    usage=record['usage'].get('prompt_tokens_details',{}).get('cached_tokens')
    if type(timing) is not int or type(usage) is not int or timing!=usage or not 0<=timing<=record['p']:
        raise RuntimeError('Unconfirmed native/cache accounting; cannot classify the sample')
    return timing


def retrieval_fixture(c,desired,tag):
    keys=tuple('RB'+hashlib.sha256((tag+str(i)).encode()).hexdigest()[:6].upper() for i in range(4))
    marks=tuple('MARK_'+x for x in ('CEDAR','LIME','ASPEN','PINE'))
    def make(lines):
        a,b,d,e=(int(lines*f) for f in (0.02,.34,.67,.985))
        nums=(a,b-a,d-b,e-d,lines-e)
        body='\nARCHIVE DATA START\n'+ROW*nums[0]
        for mark,key,count in zip(marks,keys,nums[1:]):body+=f'\nExact archive record {mark} has code {key}.\n'+ROW*count
        return msgs(body+'\nARCHIVE DATA END\n'+ASK+' Marks: '+', '.join(marks)+'.',tag)
    n0=c.count(make(0));n1=c.count(make(100))
    if not 1<=n1-n0<=6000:raise RuntimeError('Invalid CPU token budget prediction')
    n=int((desired-n0)*100/(n1-n0))
    for _ in range(4):
        messages=make(n);got=c.count(messages)
        if abs(got-desired)<=64:return messages,keys,got
        n+=int((desired-got)*100/(n1-n0))
    raise RuntimeError('Token-counted retrieval fixture did not approach the target')


def retrieval(c,target,*,save_cold=None):
    m,keys,pre=retrieval_fixture(c,target,uuid.uuid4().hex)
    r=c.stream(m,128)
    have=re.findall(r'RB[A-F0-9]{6}',r['content'])
    if r['finish']!='stop' or tuple(have)!=keys or abs(r['p']-target)>180 or cache_reuse(r)!=0:
        raise RuntimeError(f'{target} context fixture failed (actual input {r["p"]}, exact ordered codes {len(set(have)&set(keys))}/4)')
    r['cpu_count']=pre
    r['expected_tokens']=target
    if target>1_000_000:
        if save_cold is not None:save_cold(r)
        follow=c.stream(m+[{'role':'assistant','content':r['content']},{'role':'user','content':'Repeat only the fourth code.'}],64)
        if (r['p']<1_020_000 or follow['finish']!='stop' or cache_reuse(follow)<.99*r['p'] or
                re.findall(r'RB[A-F0-9]{6}',follow['content'])!=[keys[3]]):
            raise RuntimeError('Near-1M cached follow-up failed')
        r['followup']=follow
    return r


def perf(c):
    result=[]
    for count in (180,1500):  # approximately 4K and 32K after actual tokenization
        for i in range(3):
            m=msgs(ROW*count+'\nWrite a list of 40 separate short tips about organizing a personal bookshelf. Start with number 1.')
            r=c.stream(m,128)
            if r['n']!=128 or r['finish']!='length':raise RuntimeError('Matched decode sample did not reach exactly 128 tokens')
            if cache_reuse(r)!=0:raise RuntimeError('Cold performance sample reused KV')
            rates=[r['timings'].get(key) for key in ('prompt_per_second','predicted_per_second')]
            if any(type(x) not in (int,float) or not 0<x<float('inf') for x in rates):
                raise RuntimeError('Missing native prefill/decode rates')
            r.update(fixture_lines=count,repetition=i);result.append(r)
    return result


def concurrent(c,mixed=True):
    barrier=threading.Barrier(c.slots)
    stop=threading.Event();peaks=[];occupied=[]
    def watch():
        while not stop.wait(.10):
            try:
                live=c.api('/metrics').get('live',{});total=live.get('running')
                peaks.append(total if type(total) is int else 0)
                slots=live.get('slots',[])
                occupied.append(len({s.get('slot') for s in slots if type(s.get('slot')) is int
                                     and 0<=s['slot']<c.slots and s.get('state') in ('reading','decoding')}))
            except (OSError,ValueError,RuntimeError,TypeError):return
    def job(i):
        m=msgs(ROW*(1700 if mixed and i==0 else 175)+f'\nWrite an enumerated list of 80 tips for storing art supplies. Begin with "Desk {i}".')
        barrier.wait(timeout=20)
        return c.stream(m,384)
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    t=time.monotonic()
    try:
        with cf.ThreadPoolExecutor(max_workers=c.slots) as pool:
            rs=list(pool.map(job,range(c.slots)))
    finally:stop.set();watcher.join(timeout=1)
    sec=time.monotonic()-t
    if max(peaks or [0])<c.slots or max(occupied or [0])<c.slots or any(x['n']<64 for x in rs):
        raise RuntimeError('All configured native serving slots were not observed occupied')
    return {'records':rs,'peak_running':max(peaks),'peak_occupied':max(occupied),'seconds':sec,
            'aggregate_output_tok_s':sum(x['n'] for x in rs)/sec,'mixed':mixed}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=P.CASES,required=True)
    ap.add_argument('--mode',choices=('features','capacity','recovery-prefix','recovery-long','recovery-near1m','perf','concurrency','soak','lan'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if os.geteuid()!=1000 or not a.out.is_absolute():raise SystemExit('Test client requires exact non-root UID and output path')
    os.umask(0o077)
    c=Client('192.168.1.69' if a.mode=='lan' else '127.0.0.1',8080 if a.mode=='lan' else P.BENCH_PORT,P.CASES[a.case][0]);st=c.check()
    out={'status':st,'case':a.case,'mode':a.mode}
    with a.out.open('x') as f:
        def save(key,value):
            out[key]=value;f.seek(0);json.dump(out,f,indent=2);f.truncate();f.flush();os.fsync(f.fileno())
        save('completed',False)
        if a.mode in ('features','lan'):save('features',features(c))
        elif a.mode in ('capacity','recovery-prefix','recovery-long','recovery-near1m'):
            steps={'capacity':CAPACITY_TARGETS,'recovery-prefix':RECOVERY_PREFIX_TARGETS,'recovery-long':RECOVERY_LONG_TARGETS,
                   'recovery-near1m':(RECOVERY_LONG_TARGETS[-1],)}[a.mode]
            if a.mode!='capacity' and a.case not in P.RECOVERY_CASES:raise RuntimeError('Recovery ladder needs the changed placement and chunk policy')
            for length in steps:
                save(str(length),retrieval(c,length,save_cold=lambda rec:save('cold_before_followup',rec)))
                if a.mode!='capacity':time.sleep(4)
        elif a.mode=='perf':save('samples',perf(c))
        elif a.mode=='concurrency':
            if c.slots<2:raise RuntimeError('Concurrency requires a multi-slot arm')
            for i in range(3):save(f'pair-{i}',concurrent(c,mixed=(i==2)))
        elif a.mode=='soak':
            t=time.monotonic();cycles=[]
            while time.monotonic()-t<1800:
                c.check()
                if c.slots>1:cycles.append(concurrent(c,mixed=len(cycles)%4==3))
                else:
                    r=c.stream(msgs('Reply with only the integer result of 7 times 9.'),32)
                    if r['content'].strip()!='63':raise RuntimeError('Soak correctness changed')
                    cycles.append(r)
                save('cycles',cycles)
                time.sleep(min(20,max(0,1800-(time.monotonic()-t))))
            save('duration_s',time.monotonic()-t)
        save('completed',True)


if __name__=='__main__':main()
