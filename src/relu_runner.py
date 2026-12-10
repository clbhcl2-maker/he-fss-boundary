from common import OUTPUT
"""32 位环 ReLU 的独立端点实测：受保护遮罩、真实 DCF、双向随机 OT 修正。"""
import multiprocessing as mp
import secrets
import struct
import time
import traceback
import numpy as np
from common import ROOT, CONFIG, write_csv, write_json, now
from integer_reference import H
from native_backends import DCF,ROT,prepare_dcf,encode_ot,decode_ot
from secure_channel import Channel,identity,initial_schedule,inspect_frame
from session_runner import EndpointPair
from transport import DelayProxy,connect

def dealer_worker(control,writers):
    try:
        backend=DCF()
        control.send({'ready':True})
        while True:
            n=control.recv()
            if n is None:
                return
            materials,info=prepare_dcf(n,backend)
            for pipe,material in zip(writers,materials):
                blob=material['prg']+material['mask'].tobytes()+material['delta'].tobytes()+material['keys']
                pipe.send_bytes(blob)
            info['dealer_distribution_end_ns']=time.perf_counter_ns()
            control.send(info)
            # D 在真实模型中可保留状态；这里未依赖删除假设。它没有 C-S 密钥或在线监听输入。
    except Exception:
        control.send({'failure':traceback.format_exc()})
    finally:
        for pipe in writers:
            pipe.close()
        control.close()

def relu_worker(role,control,dealer):
    backend=DCF()
    role_id=0 if role=='C' else 1
    rot=None
    sock=None
    try:
        private,pub,reg_ms=identity()
        control.send({'public_identity':pub,'identity_generation_ms':reg_ms,'role':role})
        peer=control.recv()
        while True:
            request=control.recv()
            if request is None:
                break
            n=request['batch']
            z=np.frombuffer(request['input_share'],dtype='<u4').copy()
            sock=connect(request['port'])
            ch=Channel(sock,role,request['sid'])
            ch.protocol_stage='建链'
            control.send({'ready':True})
            if control.recv()!='setup':
                raise ValueError('建链信号错误')
            setup_start=time.perf_counter_ns()
            _,times=initial_schedule(ch,private,peer,'A2',b'',b'',b'')
            setup_end=time.perf_counter_ns()
            control.send({'setup_ready':True,'setup_start_ns':setup_start,'setup_end_ns':setup_end})
            if control.recv()!='prepare':
                raise ValueError('预处理信号错误')
            blob=dealer.recv_bytes()
            prg=blob[:64]
            mask=np.frombuffer(blob,dtype='<u4',count=n,offset=64)
            delta=np.frombuffer(blob,dtype=np.uint8,count=n,offset=64+n*4)
            keys=blob[64+n*5:]
            native_rot_start=time.perf_counter_ns()
            ch.protocol_stage='一次性 OT 预处理'
            rot=ROT(role_id,n)
            while True:
                outbound=rot.outbound()
                if outbound:
                    ch.send(9,protected=outbound)
                if rot.ready():
                    break
                _,inbound=ch.receive(9)
                rot.feed(inbound)
            pairs,random_choices,selected=rot.materials()
            prep_end=time.perf_counter_ns()
            control.send({'preprocessing_ready':True,'preprocessing_end_ns':prep_end,
                          'rot_initialization_ms':(prep_end-native_rot_start)/1e6})
            if control.recv()!='online':
                raise ValueError('在线信号错误')
            online_start=time.perf_counter_ns()
            ch.protocol_stage='在线整数 ReLU'
            masked=(z+mask).astype(np.uint32)
            if role=='C':
                ch.send(6,protected=masked.tobytes())
                _,peer_masked=ch.receive(6)
            else:
                _,peer_masked=ch.receive(6)
                ch.send(6,protected=masked.tobytes())
            point=(masked+np.frombuffer(peer_masked,dtype='<u4')).astype(np.uint32)
            eval_start=time.perf_counter_ns()
            beta=backend.evaluate(role_id,keys,prg,point,delta)
            eval_end=time.perf_counter_ns()
            correction=beta^random_choices
            ch.send(7,protected=np.packbits(correction,bitorder='little').tobytes())
            _,peer_correction=ch.receive(7)
            peer_correction=np.unpackbits(np.frombuffer(peer_correction,dtype=np.uint8),bitorder='little')[:n]
            own_pad=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
            messages=np.column_stack((beta.astype(np.uint32)*z-own_pad,
                                      (1-beta).astype(np.uint32)*z-own_pad)).astype(np.uint32)
            encrypted=encode_ot(messages,pairs,peer_correction,ch.sid,role_id)
            ch.send(8,protected=encrypted)
            _,peer_messages=ch.receive(8)
            received=decode_ot(peer_messages,selected,beta,ch.sid,1-role_id)
            y=(received+own_pad).astype(np.uint32)
            online_end=time.perf_counter_ns()
            control.send({'role':role,'setup_start_ns':setup_start,'setup_end_ns':setup_end,
                          'online_start_ns':online_start,'online_end_ns':online_end,
                          'dcf_evaluation_ms':(eval_end-eval_start)/1e6,
                          'events':ch.events,'output_share':y.tobytes(),'sign_share':beta.tobytes(),
                          })
            rot.close();rot=None
            sock.close();sock=None
    except Exception:
        control.send({'role':role,'failure':traceback.format_exc()})
    finally:
        if rot:
            rot.close()
        if sock:
            sock.close()
        dealer.close();control.close()

def trace_events(events,proxy_trace):
    sends={e['event']:e for e in events if e['operation']=='send'}
    depths={}
    def depth(key):
        if key not in depths:
            depths[key]=1+max([depth(k) for k in sends[key]['dependencies']] or [0])
        return depths[key]
    proxy_by_event={inspect_frame(x['frame'])['event']:x for x in proxy_trace}
    rows=[]
    for event in sorted(sends.values(),key=lambda x:x['timestamp_ns']):
        p=proxy_by_event[event['event']]
        row=dict(event)
        row['dependencies']=';'.join(event['dependencies'])
        row['public_field_sizes']=str(row['public_field_sizes'])
        row.update({'dependency_batch':depth(event['event']),
                    'proxy_received_ns':p['proxy_received_ns'],
                    'proxy_forwarded_ns':p.get('proxy_forwarded_ns','')})
        rows.append(row)
    return rows

class ReluPair(EndpointPair):
    def __init__(self):
        context=mp.get_context('spawn')
        dealer_links=[context.Pipe(duplex=False) for _ in range(2)]
        super().__init__(relu_worker,[(link[0],) for link in dealer_links])
        main,child=context.Pipe()
        self.dealer_control=main
        self.dealer_process=context.Process(target=dealer_worker,args=(child,[link[1] for link in dealer_links]))
        self.dealer_process.start();child.close()
        for link in dealer_links:
            link[0].close();link[1].close()
        self.read(self.dealer_control)

    def run_relu(self,n,rtt_ms,seed):
        proxy=DelayProxy(rtt_ms)
        try:
            rng=np.random.default_rng(seed)
            values=rng.integers(0,1<<32,n,dtype=np.uint32)
            values[:6]=[0,1,H-1,H,H+1,(1<<32)-1]
            zc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
            zs=(values-zc).astype(np.uint32)
            sid=secrets.token_bytes(16)
            for i,pipe in enumerate(self.pipes):
                pipe.send({'port':proxy.ports[i],'sid':sid,'batch':n,'input_share':[zc,zs][i].tobytes()})
            for pipe in self.pipes:
                self.read(pipe)
            proxy.ready.wait(10)
            self.pipes[1].send('setup');self.pipes[0].send('setup')
            setup=[self.read(pipe) for pipe in self.pipes]
            for pipe in self.pipes:
                pipe.send('prepare')
            self.dealer_control.send(n)
            dealer_info=self.read(self.dealer_control)
            if 'failure' in dealer_info:
                raise RuntimeError(dealer_info['failure'])
            prepared=[self.read(pipe) for pipe in self.pipes]
            for item in prepared:
                if 'failure' in item:
                    raise RuntimeError(item['failure'])
            self.pipes[1].send('online');self.pipes[0].send('online')
            outputs=[self.read(pipe) for pipe in self.pipes]
            for item in outputs:
                if 'failure' in item:
                    raise RuntimeError(item['failure'])
            # 独立验收方在计时结束后重构；D 的进程从未收到任何输出。
            reconstructed=np.frombuffer(outputs[0]['output_share'],dtype='<u4')+np.frombuffer(outputs[1]['output_share'],dtype='<u4')
            sign=np.frombuffer(outputs[0]['sign_share'],dtype=np.uint8)^np.frombuffer(outputs[1]['sign_share'],dtype=np.uint8)
            expected=np.where(values<H,values,0).astype(np.uint32)
            trace=trace_events([e for o in outputs for e in o['events']],proxy.trace)
            online=[x for x in trace if x['kind'] in (6,7,8) and x['timestamp_ns']>=min(x['online_start_ns'] for x in outputs)]
            rot_trace=[x for x in trace if x['kind']==9]
            setup_trace=[x for x in trace if x not in online and x not in rot_trace]
            online_depth={}
            def depth(key):
                if key not in online_depth:
                    item=next(x for x in online if x['event']==key)
                    deps=[x for x in item['dependencies'].split(';') if any(t['event']==x for t in online)]
                    online_depth[key]=1+max([depth(d) for d in deps] or [0])
                return online_depth[key]
            for item in online:
                depth(item['event'])
            row={'batch':n,'target_rtt_ms':rtt_ms,'protocol':'自方整数 ReLU 子模块',
                 'preprocessing_ms':(max(x['preprocessing_end_ns'] for x in prepared)-dealer_info['dealer_start_ns'])/1e6,
                 'dcf_generation_ms':dealer_info['dcf_generation_ms'],
                 'dcf_material_bytes':dealer_info['dcf_material_bytes'],
                 'rot_initialization_ms':max(x['rot_initialization_ms'] for x in prepared),
                 'rot_initialization_bytes':sum(x['length'] for x in rot_trace),
                 'online_ms':(max(x['online_end_ns'] for x in outputs)-outputs[0]['online_start_ns'])/1e6,
                 'online_bytes':sum(x['length'] for x in online),
                 'channel_setup_ms':(max(x['setup_end_ns'] for x in setup)-setup[0]['setup_start_ns'])/1e6,
                 'channel_setup_bytes':sum(x['length'] for x in setup_trace),
                 'dcf_evaluation_ms_C':outputs[0]['dcf_evaluation_ms'],
                 'dcf_evaluation_ms_S':outputs[1]['dcf_evaluation_ms'],
                 'online_dependency_batches':max(online_depth.values()),
                 'online_messages':len(online),'rot_initialization_messages':len(rot_trace),
                 'errors':int(np.count_nonzero(reconstructed!=expected)),
                 'sign_errors':int(np.count_nonzero(sign!=(values<H))),
                 'failures':0,'measurement_category':'真实构件实测' if rtt_ms==0 else '模拟链路实测',
                 'timestamp':now()}
            return row,trace
        finally:
            proxy.close()

    def close(self):
        if hasattr(self,'dealer_control'):
            try:
                self.dealer_control.send(None)
            except (OSError,EOFError):
                pass
            self.dealer_process.join(timeout=2)
            if self.dealer_process.is_alive():
                self.dealer_process.terminate();self.dealer_process.join(timeout=2)
            self.dealer_control.close()
        super().close()

def run_b(outdir=None,smoke=False):
    out=OUTPUT/'raw/B' if outdir is None else outdir
    rows=[]
    pair=ReluPair()
    try:
        for n in ([64] if smoke else CONFIG['relu_batches']):
            for rtt in ([0] if smoke else [0,80]):
                trials=1 if smoke else CONFIG['warmups']+CONFIG['repetitions']
                for i in range(trials):
                    try:
                        row,trace=pair.run_relu(n,rtt,CONFIG['synthetic_seed']+i)
                        row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],'synthetic_seed':CONFIG['synthetic_seed']+i})
                        write_csv(out/f'trace_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception as e:
                        row={'batch':n,'target_rtt_ms':rtt,'trial':i-CONFIG['warmups'],
                             'warmup':i<CONFIG['warmups'],'failures':1,'failure_reason':str(e),'timestamp':now()}
                        pair.close();pair=ReluPair()
                    rows.append(row);write_csv(out/'trials.csv',rows)
                    print(f'ReLU 子模块：批量{n}，RTT目标{rtt}毫秒，试验{i+1}/{trials}，失败{row["failures"]}',flush=True)
    finally:
        pair.close()
    return rows

if __name__=='__main__':
    import sys
    run_b(OUTPUT/'raw/B_smoke' if '--smoke' in sys.argv else None,smoke='--smoke' in sys.argv)
