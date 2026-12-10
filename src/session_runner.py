from common import OUTPUT
import multiprocessing as mp
import secrets
import time
import traceback
from pathlib import Path
from common import CONFIG, ROOT, write_csv, write_json, now
from transport import DelayProxy, connect, calibrate
from secure_channel import Channel, identity, initial_schedule, inspect_frame, CLEAR

def worker(role,pipe):
    try:
        private,pub,reg_ms=identity()
        pipe.send({'public_identity':pub,'identity_generation_ms':reg_ms,'role':role})
        peer=pipe.recv()
        while True:
            request=pipe.recv()
            if request is None:
                break
            sock=connect(request['port'])
            ch=Channel(sock,role,request['sid'])
            pipe.send({'ready':True})
            if pipe.recv()!='go':
                raise ValueError('启动信号错误')
            start=time.perf_counter_ns()
            rot=None
            if request.get('with_ot'):
                from native_backends import ROT
                rot=ROT(0 if role=='C' else 1,request.get('batch',4096))
            if request.get('clear_only'):
                if role=='C':
                    ch.send(6,{CLEAR:request['private_payload']})
                    fields,_=ch.receive(6)
                else:
                    fields,_=ch.receive(6)
                    ch.send(6,{CLEAR:request['private_payload']})
                peer_private=fields[CLEAR]
                times={}
            else:
                peer_private,times=initial_schedule(ch,private,peer,request['mode'],
                    request['public'],request['reply'],request['private_payload'],rot)
            if rot:
                while True:
                    data=rot.outbound()
                    if data:
                        ch.send(9,protected=data)
                    if rot.ready():
                        break
                    _,data=ch.receive(9)
                    rot.feed(data)
                times['rot_ready_ns']=time.perf_counter_ns()
            end=time.perf_counter_ns()
            # 比较与 IPC 在结束计时后执行；秘密负载不写日志。
            ok=peer_private==request['expected_peer_payload']
            result={'role':role,'start_ns':start,'end_ns':end,'times':times,
                    'correct':ok,'events':ch.events,'record_crypto_ms':ch.crypto_ns/1e6}
            if request.get('second_payload') is not None:
                ch.protocol_stage='已建链记录交换'
                crypto_before=ch.crypto_ns
                second_start=time.perf_counter_ns()
                payload=request['second_payload']
                if role=='C':
                    ch.send(6,{CLEAR:payload} if request.get('clear_only') else None,
                            protected=None if request.get('clear_only') else payload)
                    f,p=ch.receive(6)
                else:
                    f,p=ch.receive(6)
                    ch.send(6,{CLEAR:payload} if request.get('clear_only') else None,
                            protected=None if request.get('clear_only') else payload)
                second_end=time.perf_counter_ns()
                if request.get('clear_only'):
                    p=f[CLEAR]
                result.update({'established_start_ns':second_start,'established_end_ns':second_end,
                               'established_crypto_ms':(ch.crypto_ns-crypto_before)/1e6,
                               'established_correct':p==request['expected_second_peer']})
            if rot:
                # 仅交给独立验收控制进程，在计时外核对；绝不写入原始记录。
                result['rot_materials']=rot.materials()
                rot.close()
            pipe.send(result)
            sock.close()
    except Exception:
        pipe.send({'role':role,'failure':traceback.format_exc()})
    finally:
        pipe.close()

class EndpointPair:
    def __init__(self,worker_target=worker,extra_args=None):
        self.context=mp.get_context('spawn')
        self.processes=[]
        self.pipes=[]
        self.identity_records=[]
        for i,role in enumerate(('C','S')):
            parent,child=self.context.Pipe()
            p=self.context.Process(target=worker_target,args=(role,child)+(extra_args[i] if extra_args else ()))
            p.start();child.close()
            self.processes.append(p);self.pipes.append(parent)
        for pipe in self.pipes:
            self.identity_records.append(self.read(pipe))
        if any('failure' in x for x in self.identity_records):
            self.close()
            raise RuntimeError(str(self.identity_records))
        self.pipes[0].send(self.identity_records[1]['public_identity'])
        self.pipes[1].send(self.identity_records[0]['public_identity'])

    def read(self,pipe):
        if not pipe.poll(CONFIG['timeout_seconds']):
            raise TimeoutError('端点超时')
        return pipe.recv()

    def run(self,mode,rtt_ms,public=None,reply=None,payloads=None,clear_only=False,with_ot=False,batch=4096,second_payloads=None):
        public=public if public is not None else bytes([0xA5])*CONFIG['public_placeholder_bytes']
        reply=reply if reply is not None else bytes([0x5A])*CONFIG['public_placeholder_bytes']
        payloads=payloads if payloads is not None else [bytes([0x33])*16384,bytes([0x77])*16384]
        sid=secrets.token_bytes(16)
        proxy=DelayProxy(rtt_ms)
        try:
            for i,pipe in enumerate(self.pipes):
                pipe.send({'port':proxy.ports[i],'sid':sid,'mode':mode,'public':public,
                           'reply':reply,'private_payload':payloads[i],
                           'expected_peer_payload':payloads[1-i],'clear_only':clear_only,
                           'with_ot':with_ot,'batch':batch,
                           'second_payload':second_payloads[i] if second_payloads is not None else None,
                           'expected_second_peer':second_payloads[1-i] if second_payloads is not None else None})
            for pipe in self.pipes:
                ready=self.read(pipe)
                if 'failure' in ready:
                    raise RuntimeError(ready['failure'])
            if not proxy.ready.wait(10):
                raise TimeoutError('转发代理未就绪')
            # S 先进入接收，再由 C 开始；本地高精度时钟跨进程共享。
            self.pipes[1].send('go')
            self.pipes[0].send('go')
            outputs=[self.read(pipe) for pipe in self.pipes]
            for out in outputs:
                if 'failure' in out:
                    raise RuntimeError(out['failure'])
            start=outputs[0]['start_ns']
            end=max(x['end_ns'] for x in outputs) if with_ot else outputs[0]['end_ns']
            init_ready=max((x['times'].get('local_key_ready_ns',start) for x in outputs))
            events=[e for out in outputs for e in out['events'] if e['operation']=='send']
            sends={e['event']:e for e in events}
            depths={}
            def depth(event):
                if event in depths:
                    return depths[event]
                if event not in sends:
                    raise ValueError('依赖缺少发送记录')
                depths[event]=1+max([depth(d) for d in sends[event]['dependencies']] or [0])
                return depths[event]
            for event in sends:
                depth(event)
            proxy_by_event={inspect_frame(x['frame'])['event']:x for x in proxy.trace}
            trace=[]
            for event in sorted(events,key=lambda x:x['timestamp_ns']):
                p=proxy_by_event[event['event']]
                clean=dict(event)
                clean['dependencies']=';'.join(clean['dependencies'])
                clean['public_field_sizes']=str(clean['public_field_sizes'])
                clean.update({'proxy_received_ns':p['proxy_received_ns'],
                              'proxy_forwarded_ns':p.get('proxy_forwarded_ns',''),
                              'dependency_batch':depths[event['event']],
                              'relative_ms':(event['timestamp_ns']-start)/1e6})
                trace.append(clean)
            first_events=[x for x in events if x['protocol_stage']!='已建链记录交换']
            initial=sum(x['initialization_bytes'] for x in first_events)
            online=sum(x['online_bytes'] for x in first_events)
            rot_errors=0
            if with_ot:
                a,b=outputs[0]['rot_materials'],outputs[1]['rot_materials']
                for send,receive in ((a,b),(b,a)):
                    pairs,_,_=send
                    _,choices,selected=receive
                    for i,q in enumerate(choices):
                        rot_errors+=int(pairs[i*32+int(q)*16:i*32+(int(q)+1)*16]!=selected[i*16:(i+1)*16])
            row={'mode':mode,'target_rtt_ms':rtt_ms,
                 'session_initialization_ms':(init_ready-start)/1e6,
                 'workflow_ms':(end-start)/1e6,'initialization_bytes':initial,
                 'online_bytes':online,'total_application_bytes':initial+online,
                 'frames':len(first_events),'dependency_batches':max(depths[x['event']] for x in first_events),
                 'dependent_rtt_equivalent':max(depths[x['event']] for x in first_events)/2,
                 'errors':sum(not x['correct'] for x in outputs),'failures':0,
                 'record_crypto_ms':sum(x['record_crypto_ms'] for x in outputs),
                 'with_ot':with_ot,'rot_errors':rot_errors,
                 'rot_ready_ms':(max(x['times'].get('rot_ready_ns',start) for x in outputs)-start)/1e6,
                 'measurement_category':'真实构件实测' if rtt_ms==0 else '模拟链路实测',
                 'timestamp':now()}
            if second_payloads is not None:
                second_events=[x for x in events if x['protocol_stage']=='已建链记录交换']
                row.update({'established_workflow_ms':(outputs[0]['established_end_ns']-outputs[0]['established_start_ns'])/1e6,
                            'established_record_crypto_ms':sum(x['established_crypto_ms'] for x in outputs),
                            'established_bytes':sum(x['length'] for x in second_events),
                            'established_errors':sum(not x['established_correct'] for x in outputs)})
            return row,trace,[x['frame'] for x in sorted(proxy.trace,key=lambda x:x['proxy_received_ns'])]
        finally:
            proxy.close()

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (OSError,EOFError,BrokenPipeError):
                pass
        for p in self.processes:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate();p.join(timeout=2)
        for pipe in self.pipes:
            pipe.close()

def run_a(outdir=None):
    out=Path(outdir or OUTPUT/'raw/A')
    out.mkdir(parents=True,exist_ok=True)
    calibration=[]
    for rtt in CONFIG['rtt_ms']:
        calibration.extend(calibrate(rtt,CONFIG['warmups'],CONFIG['repetitions']))
    write_csv(out/'calibration.csv',calibration)
    rows=[]
    pair=EndpointPair()
    try:
        write_json(out/'trusted_identity_registration.json',[
            {k:(v.hex() if isinstance(v,bytes) else v) for k,v in x.items()}
            for x in pair.identity_records])
        for rtt in CONFIG['rtt_ms']:
            for i in range(CONFIG['warmups']+CONFIG['repetitions']):
                # 交替执行避免顺序与漂移；不使用相同一次性密钥配对。
                order=('A1','A2') if i%2==0 else ('A2','A1')
                for mode in order:
                    try:
                        row,trace,_=pair.run(mode,rtt)
                        row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups']})
                        write_csv(out/f'trace_{mode}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception as e:
                        row={'mode':mode,'target_rtt_ms':rtt,'trial':i-CONFIG['warmups'],
                             'warmup':i<CONFIG['warmups'],'failures':1,'failure_reason':str(e),'timestamp':now()}
                        # 保留错误，重启端点继续其余条件。
                        pair.close();pair=EndpointPair()
                    rows.append(row)
                    write_csv(out/'trials.csv',rows)
                print(f'初始化实验：RTT目标{rtt}毫秒，试验{i+1}/{CONFIG["warmups"]+CONFIG["repetitions"]}',flush=True)
    finally:
        pair.close()
    return rows

if __name__=='__main__':
    run_a()
