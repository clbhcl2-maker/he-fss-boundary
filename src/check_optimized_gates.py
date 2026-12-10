from common import OUTPUT
"""两独立进程经真实认证通道调用优化 GC；仅独立控制器重构验收。"""
import secrets,traceback
import numpy as np
from common import ROOT,write_json
from session_runner import EndpointPair
from secure_channel import Channel,identity,initial_schedule
from transport import DelayProxy,connect
from sci_backend import SCI,SciTransport
from optimized_conversion import bind_variant_spec
from finite_conversion import SHIFT

def worker(role,pipe):
    backend=None;transport=None;sock=None
    try:
        key,pub,ms=identity();pipe.send({'role':role,'public_identity':pub,'identity_generation_ms':ms});peer=pipe.recv()
        request=pipe.recv();bind_variant_spec('optimization-correctness')
        sock=connect(request['port']);ch=Channel(sock,role,request['sid']);pipe.send({'ready':True});pipe.recv()
        initial_schedule(ch,key,peer,'A2',b'',b'',b'')
        transport=SciTransport(ch);backend=SCI(role,transport,n=1024,gc=True);transport.phase='优化GC正确性验收'
        field=np.frombuffer(request['field'],dtype='<u8');n=len(field)
        fs=(np.frombuffer(secrets.token_bytes(n*2),dtype=np.uint8)&1).copy() if role=='S' else np.zeros(n*2,dtype=np.uint8)
        fc,centre_gates=backend.centre_flags(field,request['q'],fs)
        y=np.frombuffer(request['carry'],dtype='<u4');qs=(np.frombuffer(secrets.token_bytes(len(y)),dtype=np.uint8)&1).copy() if role=='S' else np.zeros(len(y),dtype=np.uint8)
        qc,carry_gates=backend.carry(y,qs,optimized=True)
        roundings=[];gate_counts=[]
        for shift,u in request['rounds']:
            zs=np.frombuffer(secrets.token_bytes(len(u)//4),dtype='<u4').copy()[:len(u)//16] if role=='S' else np.zeros(len(u)//16,dtype=np.uint32)
            zc,gates=backend.rounding(u,zs,shift,optimized=True)
            roundings.append((zc if role=='C' else zs).tobytes());gate_counts.append(gates)
        pipe.send({'flags':(fc if role=='C' else fs).tobytes(),'carry':(qc if role=='C' else qs).tobytes(),
                   'roundings':roundings,'centre_gates':centre_gates,'carry_gates':carry_gates,'round_gate_counts':gate_counts})
    except Exception:pipe.send({'failure':traceback.format_exc()})
    finally:
        if backend:backend.close()
        if transport:transport.close()
        if sock:sock.close()
        pipe.close()

def validate():
    q=1099511480321;h=(q+1)//2
    totals=[0,1,h-1,h,h+1,q-1,q,q+1,q+h-1,q+h,q+h+1,2*q-2]
    totals += [secrets.randbelow(2*q-1) for _ in range(1000)]
    fc=[];fs=[]
    for t in totals:
        lo=max(0,t-(q-1));hi=min(q-1,t);a=lo+secrets.randbelow(hi-lo+1);fc.append(a);fs.append(t-a)
    carry_c=np.array([0,0,(1<<32)-1,(1<<32)-1,1,(1<<31),*[secrets.randbits(32) for _ in range(1000)]],dtype=np.uint32)
    carry_s=np.array([0,1,0,1,(1<<32)-1,(1<<31),*[secrets.randbits(32) for _ in range(1000)]],dtype=np.uint32)
    rounds_c=[];rounds_s=[];expected=[]
    for shift in (1,12,SHIFT,62):
        half=1<<(shift-1)
        values=[0,1,-1,half-1,half,half+1,-half+1,-half,-half-1]
        for multiple in (1,2,3,100,(1<<31)-1,(1<<31),(1<<32)-1):
            values += [sign*(multiple*(1<<shift)+half+d) for sign in (1,-1) for d in (-1,0,1)]
        values += [sign*secrets.randbits(92) for sign in (1,-1) for _ in range(300)]
        c=[secrets.randbits(128) for _ in values];s=[(v-a)%(1<<128) for v,a in zip(values,c)]
        rounds_c.append((shift,b''.join(v.to_bytes(16,'little') for v in c)));rounds_s.append((shift,b''.join(v.to_bytes(16,'little') for v in s)))
        expected.append(np.array([(((abs(v)+half)>>shift)*(1 if v>=0 else -1))&((1<<32)-1) for v in values],dtype=np.uint32))
    pair=EndpointPair(worker);proxy=DelayProxy(0)
    try:
        sid=secrets.token_bytes(16)
        for i,p in enumerate(pair.pipes):
            p.send({'port':proxy.ports[i],'sid':sid,'q':q,'field':np.array(fc if i==0 else fs,dtype=np.uint64).tobytes(),
                    'carry':(carry_c if i==0 else carry_s).tobytes(),'rounds':rounds_c if i==0 else rounds_s})
        for p in pair.pipes:pair.read(p)
        for p in pair.pipes:p.send('go')
        out=[pair.read(p) for p in pair.pipes]
        flags=np.frombuffer(out[0]['flags'],dtype=np.uint8)^np.frombuffer(out[1]['flags'],dtype=np.uint8)
        wanted=np.array([v for t in totals for v in (int(t>=h),int(t>=q+h))],dtype=np.uint8)
        carry=np.frombuffer(out[0]['carry'],dtype=np.uint8)^np.frombuffer(out[1]['carry'],dtype=np.uint8)
        carry_ref=((carry_c.astype(np.uint64)+carry_s.astype(np.uint64))>>32).astype(np.uint8)
        rerrors=[]
        for i,w in enumerate(expected):
            got=np.frombuffer(out[0]['roundings'][i],dtype='<u4')+np.frombuffer(out[1]['roundings'][i],dtype='<u4')
            rerrors.append(int(np.count_nonzero(got!=w)))
        result={'类别':'真实优化GC正确性检查','centre_cases':len(totals),'centre_flag_errors':int(np.count_nonzero(flags!=wanted)),
                'carry_cases':len(carry),'carry_errors':int(np.count_nonzero(carry!=carry_ref)),
                'round_cases':sum(len(x) for x in expected),'round_errors':sum(rerrors),'round_shifts':[1,12,SHIFT,62],
                'centre_AND_gates':out[0]['centre_gates'],'carry_AND_gates':out[0]['carry_gates'],'round_AND_gates':out[0]['round_gate_counts'],
                '范围':'正负半整数、奇素数阈值两侧、域份额绕回、32位进位端点、随机92位有符号整数；128位份额全随机。'}
        if result['centre_flag_errors'] or result['carry_errors'] or result['round_errors']:raise ValueError(result)
        return result
    finally:proxy.close();pair.close()

if __name__=='__main__':
    result=validate();write_json(OUTPUT/'diagnostics/gc_optimization_20261013/optimized_gate_correctness.json',result);print(result)
