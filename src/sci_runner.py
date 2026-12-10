from common import OUTPUT
"""CrypTFlow2 作者 SCI 的整数 ReLU：相同记录保护及实际延迟代理。"""
import secrets,time,traceback
import numpy as np
from common import ROOT,CONFIG,write_csv,write_json,now
from integer_reference import H
from secure_channel import Channel,identity,initial_schedule
from session_runner import EndpointPair
from relu_runner import trace_events
from sci_backend import SCI,SciTransport
from transport import DelayProxy,connect,calibrate

def sci_worker(role,control):
    backend=None;transport=None;sock=None
    try:
        private,pub,reg_ms=identity()
        control.send({'public_identity':pub,'identity_generation_ms':reg_ms,'role':role})
        peer=control.recv()
        while True:
            request=control.recv()
            if request is None:break
            x=np.frombuffer(request['input_share'],dtype='<u4').copy()
            sock=connect(request['port']);ch=Channel(sock,role,request['sid'])
            control.send({'ready':True})
            if control.recv()!='setup':raise ValueError('建链信号错误')
            start=time.perf_counter_ns()
            initial_schedule(ch,private,peer,'A2',b'',b'',b'')
            end=time.perf_counter_ns()
            control.send({'setup_start_ns':start,'setup_end_ns':end})
            if control.recv()!='prepare':raise ValueError('预处理信号错误')
            prep_start=time.perf_counter_ns()
            ch.protocol_stage='一次性 SCI 预处理'
            transport=SciTransport(ch);backend=SCI(role,transport)
            prep_end=time.perf_counter_ns()
            control.send({'preprocessing_start_ns':prep_start,'preprocessing_end_ns':prep_end})
            if control.recv()!='online':raise ValueError('在线信号错误')
            transport.phase='SCI 在线整数 ReLU';ch.protocol_stage=transport.phase
            online_start=time.perf_counter_ns()
            y=backend.relu(x)
            online_end=time.perf_counter_ns()
            control.send({'role':role,'online_start_ns':online_start,'online_end_ns':online_end,
                          'events':ch.events,'output_share':y.tobytes()})
            backend.close();backend=None;transport.close();transport=None
            sock.close();sock=None
    except Exception:
        control.send({'role':role,'failure':traceback.format_exc()})
    finally:
        if backend:backend.close()
        if transport:transport.close()
        if sock:sock.close()
        control.close()

def phase_depth(trace):
    mapping={r['event']:r for r in trace};memo={}
    def depth(key):
        if key not in memo:
            deps=[x for x in mapping[key]['dependencies'].split(';') if x in mapping]
            memo[key]=1+max([depth(x) for x in deps] or [0])
        return memo[key]
    return max([depth(k) for k in mapping] or [0])

class SciPair(EndpointPair):
    def __init__(self):super().__init__(sci_worker)
    def run_sci(self,n,rtt_ms,seed):
        proxy=DelayProxy(rtt_ms)
        try:
            rng=np.random.default_rng(seed)
            values=rng.integers(0,1<<32,n,dtype=np.uint32)
            values[:min(n,6)]=[0,1,H-1,H,H+1,(1<<32)-1][:min(n,6)]
            xc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy();xs=(values-xc).astype(np.uint32)
            sid=secrets.token_bytes(16)
            for i,p in enumerate(self.pipes):p.send({'port':proxy.ports[i],'sid':sid,'input_share':(xc if i==0 else xs).tobytes()})
            for p in self.pipes:self.read(p)
            if not proxy.ready.wait(10):raise TimeoutError('转发代理未就绪')
            for p in self.pipes:p.send('setup')
            setup=[self.read(p) for p in self.pipes]
            for p in self.pipes:p.send('prepare')
            prepared=[self.read(p) for p in self.pipes]
            for p in self.pipes:p.send('online')
            outputs=[self.read(p) for p in self.pipes]
            for item in outputs+prepared+setup:
                if 'failure' in item:raise RuntimeError(item['failure'])
            reconstructed=np.frombuffer(outputs[0]['output_share'],dtype='<u4')+np.frombuffer(outputs[1]['output_share'],dtype='<u4')
            expected=np.where(values<H,values,0).astype(np.uint32)
            trace=trace_events(outputs[0]['events']+outputs[1]['events'],proxy.trace)
            pre=[x for x in trace if x['kind']==9];online=[x for x in trace if x['kind']==12];link=[x for x in trace if x['kind'] not in (9,12)]
            row={'batch':n,'target_rtt_ms':rtt_ms,'protocol':'SCI 作者整数 ReLU',
                 'preprocessing_ms':(max(x['preprocessing_end_ns'] for x in prepared)-prepared[0]['preprocessing_start_ns'])/1e6,
                 'preprocessing_bytes':sum(x['length'] for x in pre),
                 'preprocessing_native_bytes':sum(x.get('native_payload_bytes',0) for x in pre),
                 'online_ms':(max(x['online_end_ns'] for x in outputs)-outputs[0]['online_start_ns'])/1e6,
                 'online_bytes':sum(x['length'] for x in online),'online_native_bytes':sum(x.get('native_payload_bytes',0) for x in online),
                 'online_dependency_batches':phase_depth(online),'online_messages':len(online),
                 'preprocessing_messages':len(pre),'preprocessing_dependency_batches':phase_depth(pre),
                 'channel_setup_ms':(max(x['setup_end_ns'] for x in setup)-setup[0]['setup_start_ns'])/1e6,
                 'channel_setup_bytes':sum(x['length'] for x in link),
                 'errors':int(np.count_nonzero(reconstructed!=expected)),'failures':0,
                 'measurement_category':'真实构件实测' if not rtt_ms else '模拟链路实测','timestamp':now()}
            return row,trace
        except Exception:
            write_json(OUTPUT/'diagnostics/sci_failed_wire_metadata.json',
                       [{'meta':__import__('secure_channel').inspect_frame(item['frame']),
                         'proxy_received_ns':item['proxy_received_ns']} for item in proxy.trace])
            raise
        finally:proxy.close()

def run_sci(out=None,smoke=False):
    out=OUTPUT/'raw/SCI' if out is None else out
    out.mkdir(parents=True,exist_ok=True)
    if not smoke:write_csv(out/'calibration.csv',[row for rtt in (0,80) for row in calibrate(rtt)])
    rows=[];pair=SciPair()
    try:
        for n in ([64] if smoke else CONFIG['relu_batches']):
            for rtt in ([0] if smoke else [0,80]):
                for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                    try:
                        row,trace=pair.run_sci(n,rtt,CONFIG['synthetic_seed']+i)
                        write_csv(out/f'trace_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception as e:
                        row={'batch':n,'target_rtt_ms':rtt,'failures':1,'failure_reason':str(e),'timestamp':now()}
                        pair.close();pair=SciPair()
                    row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],'synthetic_seed':CONFIG['synthetic_seed']+i})
                    rows.append(row);write_csv(out/'trials.csv',rows)
                    print(f'SCI整数ReLU：批量{n}，目标往返{rtt}毫秒，试验{i+1}，失败{row["failures"]}',flush=True)
    finally:pair.close()
    return rows

if __name__=='__main__':
    import sys
    run_sci(OUTPUT/'raw/SCI_smoke' if '--smoke' in sys.argv else None,'--smoke' in sys.argv)
