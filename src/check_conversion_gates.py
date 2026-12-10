from common import OUTPUT
"""真实 GC 中心化、半整数取整及环端点检查；重构只在独立验收控制器。"""
import secrets,traceback
import numpy as np
from common import ROOT,write_json
from session_runner import EndpointPair
from secure_channel import Channel,identity,initial_schedule
from transport import DelayProxy,connect
from sci_backend import SCI,SciTransport
from finite_conversion import SHIFT

def check_worker(role,pipe):
    backend=None;transport=None;sock=None
    try:
        key,pub,ms=identity();pipe.send({'role':role,'public_identity':pub,'identity_generation_ms':ms});peer=pipe.recv()
        request=pipe.recv();sock=connect(request['port']);ch=Channel(sock,role,request['sid'])
        pipe.send({'ready':True});pipe.recv();initial_schedule(ch,key,peer,'A2',b'',b'',b'')
        transport=SciTransport(ch);backend=SCI(role,transport,n=16,gc=True)
        transport.phase='真实GC边界正确性检查'
        field=np.frombuffer(request['field_share'],dtype='<u8');count=len(field)
        mask=secrets.token_bytes(count*16) if role=='S' else bytes(count*16)
        converted,_=backend.centre(field,request['q'],mask)
        u=request['u_share'];zs=np.frombuffer(secrets.token_bytes(len(u)//4),dtype='<u4').copy()[:len(u)//16] if role=='S' else np.zeros(len(u)//16,dtype=np.uint32)
        rounded,_=backend.rounding(u,zs,request['shift'],optimized=request['optimized'])
        pipe.send({'centre_share':converted if role=='C' else mask,'round_share':rounded.tobytes() if role=='C' else zs.tobytes()})
        backend.close();backend=None;transport.close();transport=None;sock.close();sock=None
    except Exception:pipe.send({'failure':traceback.format_exc()})
    finally:
        if backend:backend.close()
        if transport:transport.close()
        if sock:sock.close()
        pipe.close()

def validate_gates(shift=SHIFT,optimized=False):
    q=1099511480321;mod=1<<128
    field=[0,1,(q-1)//2,(q+1)//2,q-2,q-1]
    fc=np.array([secrets.randbelow(q) for _ in field],dtype=np.uint64);fs=(np.array(field,dtype=np.uint64)+q-fc)%q
    half=1<<(shift-1)
    values=[0,1,-1,half-1,half,half+1,-half+1,-half,-half-1,
            ((1<<31)-1)<<shift,-(1<<31)<<shift,(1<<31)<<shift,(1<<32)<<shift]
    uc=[secrets.randbits(128) for _ in values];us=[(v-a)%mod for v,a in zip(values,uc)]
    pair=EndpointPair(check_worker);proxy=DelayProxy(0)
    try:
        sid=secrets.token_bytes(16)
        for i,p in enumerate(pair.pipes):
            p.send({'port':proxy.ports[i],'sid':sid,'q':q,'shift':shift,'optimized':optimized,'field_share':(fc if i==0 else fs).tobytes(),
                    'u_share':b''.join(v.to_bytes(16,'little') for v in (uc if i==0 else us))})
        for p in pair.pipes:pair.read(p)
        for p in pair.pipes:p.send('go')
        output=[pair.read(p) for p in pair.pipes]
        for r in output:
            if 'failure' in r:raise RuntimeError(r['failure'])
        centres=[(int.from_bytes(output[0]['centre_share'][i*16:(i+1)*16],'little')+
                  int.from_bytes(output[1]['centre_share'][i*16:(i+1)*16],'little'))%mod for i in range(len(field))]
        expected_centres=[(v if v<=(q-1)//2 else v-q)%mod for v in field]
        rounded=np.frombuffer(output[0]['round_share'],dtype='<u4')+np.frombuffer(output[1]['round_share'],dtype='<u4')
        expected=[]
        for v in values:
            t=(abs(v)+half)>>shift
            if v<0:t=-t
            expected.append(t&((1<<32)-1))
        return {'类别':'真实GC正确性检查','shift':shift,'optimized':optimized,'centre_cases':len(field),'round_cases':len(values),
                'centre_errors':sum(a!=b for a,b in zip(centres,expected_centres)),
                'round_errors':int(np.count_nonzero(rounded!=np.array(expected,dtype=np.uint32))),
                '覆盖':'零、正负半整数两侧、奇素数中心端点、32位有符号端点、环绕回；全部随机份额由安全随机源产生。'}
    finally:proxy.close();pair.close()

if __name__=='__main__':
    result=validate_gates();write_json(OUTPUT/'raw/conversion_gate_correctness.json',result)
    print(result)
    if result['centre_errors'] or result['round_errors']:raise RuntimeError('真实GC验收失败')
