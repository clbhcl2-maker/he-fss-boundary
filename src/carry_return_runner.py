from common import OUTPUT
"""实际 GC 安全进位与双 CKKS 密文回流子模块；不包含未运行的安全转换。"""
import secrets,struct,time,traceback
import numpy as np
from common import ROOT,CONFIG,write_csv,write_json,now
from secure_channel import Channel,identity,initial_schedule
from session_runner import EndpointPair
from relu_runner import trace_events
from sci_backend import SCI,SciTransport
from sci_runner import phase_depth
from transport import DelayProxy,connect,calibrate
from optimized_conversion import bind_variant_spec

def carry_worker(role,control):
    import tenseal as ts
    backend=None;transport=None;sock=None
    try:
        private,pub,reg_ms=identity()
        record={'public_identity':pub,'identity_generation_ms':reg_ms,'role':role}
        ctx=None
        if role=='C':
            from tenseal import sealapi
            key_start=time.perf_counter_ns()
            ctx=ts.context(ts.SCHEME_TYPE.CKKS,poly_modulus_degree=8192,
                           coeff_mod_bit_sizes=[60,54,54,50],n_threads=1)
            # 采用实际会被重缩放移除的素数作为编码尺度，使 S*S/q 与 S 相容。
            # 这是实际编码参数选择，不修改已有密文的尺度元数据。
            primes=sealapi.CoeffModulus.Create(8192,[60,54,54,50])
            ctx.global_scale=float(primes[2].value())
            public=ctx.serialize(save_public_key=True,save_secret_key=False,
                                 save_galois_keys=False,save_relin_keys=False)
            record.update({'ckks_public_context':public,'ckks_registration_ms':(time.perf_counter_ns()-key_start)/1e6})
        control.send(record);peer=control.recv()
        while True:
            request=control.recv()
            if request is None:break
            n=request['batch'];y=np.frombuffer(request['share'],dtype='<u4').copy()
            optimized=request.get('optimized_carry',False);bind_variant_spec('carry-opt' if optimized else 'baseline')
            if role=='S':
                ctx=ts.context_from(request['ckks_public_context'],n_threads=1)
                if ctx.is_private():raise ValueError('S 不得持有 CKKS 私钥')
            sock=connect(request['port']);ch=Channel(sock,role,request['sid'])
            control.send({'ready':True})
            if control.recv()!='setup':raise ValueError('建链信号错误')
            setup_start=time.perf_counter_ns()
            initial_schedule(ch,private,peer,'A2',request['ckks_public_context'],b'',b'')
            setup_end=time.perf_counter_ns()
            control.send({'setup_start_ns':setup_start,'setup_end_ns':setup_end})
            if control.recv()!='prepare':raise ValueError('GC 预处理信号错误')
            q_s=(np.frombuffer(secrets.token_bytes(n),dtype=np.uint8)&1).copy() if role=='S' else np.zeros(n,dtype=np.uint8)
            prep_start=time.perf_counter_ns()
            ch.protocol_stage='一次性 GC 预处理'
            transport=SciTransport(ch);transport.phase=ch.protocol_stage
            backend=SCI(role,transport,n=n,gc=True)
            prep_end=time.perf_counter_ns()
            control.send({'preprocessing_start_ns':prep_start,'preprocessing_end_ns':prep_end})
            if control.recv()!='online':raise ValueError('在线信号错误')
            transport.phase='GC 安全进位';ch.protocol_stage=transport.phase
            online_start=time.perf_counter_ns()
            q_c,gates=backend.carry(y,q_s,optimized=optimized)
            carry_end=time.perf_counter_ns()
            ch.protocol_stage='CKKS 双密文回流';transport.phase=ch.protocol_stage
            local_start=time.perf_counter_ns()
            if role=='C':
                # A/B 均调用成熟库实际加密，消耗新的内部安全随机数。
                a=ts.ckks_vector(ctx,(y.astype(np.float64)/4096).tolist()).serialize()
                b=ts.ckks_vector(ctx,((1<<20)*q_c.astype(np.float64)).tolist()).serialize()
                encoded=struct.pack('!II',len(a),len(b))+a+b
                ch.send(14,protected=encoded,deps=[x for x in transport.consumed if x])
                final_cipher=None
            else:
                encoded=transport.receive_application(14)
                alen,blen=struct.unpack_from('!II',encoded)
                if len(encoded)!=8+alen+blen:raise ValueError('双密文长度错误')
                a=ts.ckks_vector_from(ctx,encoded[8:8+alen]);b=ts.ckks_vector_from(ctx,encoded[8+alen:])
                d=(1-2*q_s.astype(np.int64)).astype(np.float64)
                returned=a+y.astype(np.float64)/4096-b*d-(1<<20)*q_s.astype(np.float64)
                final_cipher=returned.serialize()
            online_end=time.perf_counter_ns()
            result={'role':role,'online_start_ns':online_start,'online_end_ns':online_end,
                    'carry_ms':(carry_end-online_start)/1e6,'return_stage_ms':(online_end-local_start)/1e6,
                    'gc_and_gates':gates,'events':ch.events,'carry_output_share':q_c.tobytes() if role=='C' else q_s.tobytes(),
                    'final_cipher_for_independent_verifier':final_cipher}
            if role=='C':
                # 仅交给独立正确性验收控制器，位于计时外；不传给 S 或 D，不写盘。
                result['private_context_for_independent_verifier']=ctx.serialize(save_secret_key=True,save_galois_keys=False,save_relin_keys=False)
            control.send(result)
            backend.close();backend=None;transport.close();transport=None
            sock.close();sock=None
    except Exception:
        control.send({'role':role,'failure':traceback.format_exc()})
    finally:
        if backend:backend.close()
        if transport:transport.close()
        if sock:sock.close()
        control.close()

class CarryReturnPair(EndpointPair):
    def __init__(self,optimized=False):
        self.optimized=optimized;super().__init__(carry_worker)
    def checked(self,p):
        item=self.read(p)
        if 'failure' in item:raise RuntimeError(item['failure'])
        return item
    def run_carry(self,n,rtt,seed):
        import tenseal as ts
        proxy=DelayProxy(rtt)
        try:
            # 合成非负 ReLU 输出环元素。仅测论文 5.7 子接口，不声称已完成转换。
            values=np.random.default_rng(seed).integers(0,1<<31,n,dtype=np.uint32)
            values[:min(n,4)]=[0,1,(1<<31)-1,4096][:min(n,4)]
            yc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy();ys=(values-yc).astype(np.uint32)
            sid=secrets.token_bytes(16);public=self.identity_records[0]['ckks_public_context']
            for i,p in enumerate(self.pipes):
                p.send({'batch':n,'share':(yc if i==0 else ys).tobytes(),'port':proxy.ports[i],
                        'sid':sid,'ckks_public_context':public,'optimized_carry':self.optimized})
            for p in self.pipes:self.checked(p)
            if not proxy.ready.wait(10):raise TimeoutError('代理未就绪')
            for p in self.pipes:p.send('setup')
            setup=[self.checked(p) for p in self.pipes]
            for p in self.pipes:p.send('prepare')
            prep=[self.checked(p) for p in self.pipes]
            for p in self.pipes:p.send('online')
            out=[self.checked(p) for p in self.pipes]
            gc=np.frombuffer(out[0]['carry_output_share'],dtype=np.uint8)^np.frombuffer(out[1]['carry_output_share'],dtype=np.uint8)
            expected_carry=((yc.astype(np.uint64)+ys.astype(np.uint64))>>32).astype(np.uint8)
            verifier=ts.context_from(out[0]['private_context_for_independent_verifier'],n_threads=1)
            decoded=np.array(ts.ckks_vector_from(verifier,out[1]['final_cipher_for_independent_verifier']).decrypt())
            expected=values.astype(np.float64)/4096
            trace=trace_events(out[0]['events']+out[1]['events'],proxy.trace)
            pre=[x for x in trace if x['kind']==9];online=[x for x in trace if x['kind'] in (13,14)];link=[x for x in trace if x['kind'] not in (9,13,14)]
            row={'batch':n,'target_rtt_ms':rtt,'protocol':'GC安全进位与双CKKS密文回流子模块',
                 'optimization_variant':'optimized' if self.optimized else 'baseline',
                 'preprocessing_ms':(max(x['preprocessing_end_ns'] for x in prep)-prep[0]['preprocessing_start_ns'])/1e6,
                 'preprocessing_bytes':sum(x['length'] for x in pre),
                 'online_ms':(out[1]['online_end_ns']-out[0]['online_start_ns'])/1e6,
                 'online_bytes':sum(x['length'] for x in online),'online_messages':len(online),
                 'online_dependency_batches':phase_depth(online),'gc_and_gates':out[0]['gc_and_gates'],
                 'carry_ms_C':out[0]['carry_ms'],'carry_ms_S':out[1]['carry_ms'],
                 'channel_setup_ms':(max(x['setup_end_ns'] for x in setup)-setup[0]['setup_start_ns'])/1e6,
                 'channel_setup_bytes':sum(x['length'] for x in link),
                 'carry_errors':int(np.count_nonzero(gc!=expected_carry)),
                 'ckks_return_max_abs_error':float(np.max(np.abs(decoded-expected))),
                 'ckks_return_grid_errors':int(np.count_nonzero(np.rint(decoded*4096).astype(np.int64)!=values.astype(np.int64))),
                 'failures':0,'complete_boundary_measured':False,'timestamp':now(),
                 'measurement_category':'真实构件实测' if not rtt else '模拟链路实测'}
            return row,trace
        except Exception:
            write_json(OUTPUT/'diagnostics/carry_failed_wire_metadata.json',
                       [{'meta':__import__('secure_channel').inspect_frame(x['frame'])} for x in proxy.trace])
            raise
        finally:proxy.close()

def run_carry(out=None,smoke=False,probe_batch=64,optimized=None):
    out=OUTPUT/'raw/carry_return' if out is None else out
    optimized=CONFIG.get('carry_optimized',False) if optimized is None else optimized
    out.mkdir(parents=True,exist_ok=True);rows=[];pair=CarryReturnPair(optimized)
    write_json(out/'public_registration.json',
               [{'role':x['role'],'identity_generation_ms':x['identity_generation_ms'],
                 'ckks_registration_ms':x.get('ckks_registration_ms'),
                 'public_context_bytes':len(x.get('ckks_public_context',b''))} for x in pair.identity_records])
    if not smoke:write_csv(out/'calibration.csv',[x for rtt in (0,80) for x in calibrate(rtt)])
    try:
        for rtt in ([0] if smoke else [0,80]):
            n=probe_batch if smoke else CONFIG['primary_batch']
            for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                try:
                    row,trace=pair.run_carry(n,rtt,CONFIG['synthetic_seed']+i)
                    write_csv(out/f'trace_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                except Exception as e:
                    row={'batch':n,'target_rtt_ms':rtt,'failures':1,'failure_reason':str(e),'timestamp':now()}
                    pair.close();pair=CarryReturnPair(optimized)
                row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],'synthetic_seed':CONFIG['synthetic_seed']+i})
                rows.append(row);write_csv(out/'trials.csv',rows)
                print(f'安全进位及密文回流：批量{n}，目标往返{rtt}毫秒，试验{i+1}，失败{row["failures"]}',flush=True)
                if row.get('carry_errors',0) or row.get('ckks_return_grid_errors',0):
                    raise RuntimeError('正确性验收失败，保留记录并停止当前配置')
    finally:pair.close()
    return rows

if __name__=='__main__':
    import sys
    smoke='--smoke' in sys.argv
    run_carry(OUTPUT/'raw/carry_return_prime_scale_smoke' if smoke else None,smoke,
              4096 if '--batch4096' in sys.argv else 64)
