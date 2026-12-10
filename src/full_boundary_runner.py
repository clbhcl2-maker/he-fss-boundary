from common import OUTPUT, NATIVE_DIR
"""真实分阶段有限 Linear–ReLU 边界：单素数 CKKS 私有转换、DCF/OT、GC 进位及回流。"""
import multiprocessing as mp,secrets,struct,time,traceback
import numpy as np
from common import ROOT,CONFIG,write_csv,write_json,now,fingerprint
from secure_channel import Channel,identity,initial_schedule
from session_runner import EndpointPair
from relu_runner import dealer_worker,trace_events
from native_backends import DCF,ROT,encode_ot,decode_ot
from sci_backend import SCI,SciTransport
from sci_runner import phase_depth
from transport import DelayProxy,connect,calibrate
from finite_conversion import N,P,SHIFT,cosine_table,product_send,product_receive,finite_reference
from optimized_conversion import NativeProductPads,centre_send,centre_receive,bind_variant_spec
REAL_INPUT_BITS=44
REAL_OUTPUT_BITS=38
REAL_SHIFT=P+REAL_OUTPUT_BITS-12

def prepare_rot(ch,role,n):
    state=ROT(0 if role=='C' else 1,n)
    while True:
        data=state.outbound()
        if data:ch.send(9,protected=data)
        if state.ready():break
        _,data=ch.receive(9);state.feed(data)
    return state,state.materials()

def full_worker(role,control,dealer):
    import tenseal as ts
    from tenseal import sealapi as seal
    import tenseal.sealapi.util as util
    product_rot=None;relu_rot=None;centre_rot=None;gc=None;activation_backend=None;transport=None;sock=None
    try:
        cosine=cosine_table()
        parameters=seal.EncryptionParameters(seal.SCHEME_TYPE.CKKS)
        parameters.set_poly_modulus_degree(N)
        primes=seal.CoeffModulus.Create(N,[40,40,40]);parameters.set_coeff_modulus(primes)
        native_context=seal.SEALContext(parameters,True,seal.SEC_LEVEL_TYPE.TC128)
        if not native_context.parameters_set():raise ValueError(native_context.parameters_error_message())
        q=primes[0].value();ntt=util.NTTTables(13,seal.Modulus(q))
        encoder=seal.CKKSEncoder(native_context);evaluator=seal.Evaluator(native_context)
        private,pub,reg_ms=identity();identity_record={'role':role,'public_identity':pub,'identity_generation_ms':reg_ms}
        if role=='C':
            registration=time.perf_counter_ns()
            ctx=ts.context(ts.SCHEME_TYPE.CKKS,N,coeff_mod_bit_sizes=[40,40,40],n_threads=1);ctx.global_scale=2**30
            ctx_return=ts.context(ts.SCHEME_TYPE.CKKS,N,coeff_mod_bit_sizes=[60,54,54,50],n_threads=1)
            return_primes=seal.CoeffModulus.Create(N,[60,54,54,50]);ctx_return.global_scale=float(return_primes[2].value())
            sk_plain=ctx.secret_key().data.data()
            sk=np.array([sk_plain.data(i) for i in range(N)],dtype=np.uint64)
            contexts=[c.serialize(save_public_key=True,save_secret_key=False,save_galois_keys=False,save_relin_keys=False) for c in (ctx,ctx_return)]
            public_contexts=struct.pack('!II',len(contexts[0]),len(contexts[1]))+b''.join(contexts)
            identity_record.update({'ckks_public_contexts':public_contexts,'ckks_registration_ms':(time.perf_counter_ns()-registration)/1e6})
        control.send(identity_record);peer=control.recv()
        while True:
            request=control.recv()
            if request is None:break
            n=request['batch'];public_contexts=request['ckks_public_contexts']
            real=request.get('load_mode','synthetic')=='real_yolo_boundary'
            terms=request.get('reduction_length',1)
            output_bits=REAL_OUTPUT_BITS if real else 30
            round_shift=REAL_SHIFT if real else SHIFT
            activation=request.get('activation','dcf_ot')
            variant=request.get('optimization','baseline')
            if variant not in ('baseline','circuit','native'):raise ValueError('未知的有限边界优化版本')
            optimized=variant!='baseline';bind_variant_spec(variant)
            native=NativeProductPads() if variant=='native' else None
            if role=='S':
                a,b=struct.unpack_from('!II',public_contexts)
                if len(public_contexts)!=8+a+b:raise ValueError('公开上下文长度错误')
                ctx=ts.context_from(public_contexts[8:8+a],n_threads=1)
                ctx_return=ts.context_from(public_contexts[8+a:],n_threads=1)
                if ctx.is_private() or ctx_return.is_private():raise ValueError('S 持有不允许的 CKKS 私钥')
                weights=np.frombuffer(request['weights'],dtype='<f8');bias=np.frombuffer(request['bias'],dtype='<f8')
                if real:weights=weights.reshape(n,terms)
            if role=='C':
                encryption_start=time.perf_counter_ns()
                inputs=np.frombuffer(request['input'],dtype='<f8')
                if real:
                    inputs=inputs.reshape(n,terms)
                    # Balance input encryption and plaintext encoding precision.
                    # Real Conv needs more precision than the diagonal workload.
                    # 2^44 * (q_drop/2^6) / q_drop == 2^38.
                    input_ciphers=[ts.ckks_vector(ctx,inputs[:,j].tolist(),scale=2**REAL_INPUT_BITS).serialize() for j in range(terms)]
                else:input_cipher=ts.ckks_vector(ctx,inputs.tolist()).serialize()
                input_encryption_ms=(time.perf_counter_ns()-encryption_start)/1e6
            sock=connect(request['port']);ch=Channel(sock,role,request['sid']);control.send({'ready':True})
            if control.recv()!='setup':raise ValueError('建链信号错误')
            setup_start=time.perf_counter_ns();initial_schedule(ch,private,peer,'A2',public_contexts,b'',b'');setup_end=time.perf_counter_ns()
            control.send({'setup_start_ns':setup_start,'setup_end_ns':setup_end})
            if control.recv()!='prepare':raise ValueError('预处理信号错误')
            prep_start=time.perf_counter_ns();ch.protocol_stage='完整边界一次性预处理'
            product_rot,product_material=prepare_rot(ch,role,N*40)
            if activation=='dcf_ot':relu_rot,relu_material=prepare_rot(ch,role,n)
            if optimized:centre_rot,centre_material=prepare_rot(ch,role,2*N)
            if activation=='dcf_ot':
                blob=dealer.recv_bytes();prg=blob[:64]
                mask=np.frombuffer(blob,dtype='<u4',count=n,offset=64)
                delta=np.frombuffer(blob,dtype=np.uint8,count=n,offset=64+n*4);keys=blob[64+n*5:]
            transport=SciTransport(ch);transport.phase='完整边界一次性 GC 预处理';ch.protocol_stage=transport.phase
            if activation=='sci':activation_backend=SCI(role,transport)
            gc=SCI(role,transport,n=N,gc=True)
            prep_end=time.perf_counter_ns();control.send({'preprocessing_start_ns':prep_start,'preprocessing_end_ns':prep_end})
            if control.recv()!='online':raise ValueError('边界在线信号错误')
            stages={};online_start=time.perf_counter_ns();transport.phase='CKKS输入与仿射'
            if role=='C':
                if real:
                    for encoded_input in input_ciphers:transport.send_application(14,encoded_input)
                else:transport.send_application(14,input_cipher)
            else:
                if real:
                    # Column packing: d slots per column, K encrypted products.
                    # Sum at Q24-equivalent scale, then exactly one rescale.
                    ct=None
                    for j in range(terms):
                        term=ts.ckks_vector_from(ctx,transport.receive_application(14)).ciphertext()[0]
                        pt_w=seal.Plaintext();encoder.encode(weights[:,j].tolist(),float(primes[1].value())*2**(REAL_OUTPUT_BITS-REAL_INPUT_BITS),pt_w)
                        evaluator.multiply_plain_inplace(term,pt_w)
                        if ct is None:ct=term
                        else:evaluator.add_inplace(ct,term)
                    evaluator.rescale_to_next_inplace(ct)
                else:
                    input_cipher=transport.receive_application(14)
                    ct=ts.ckks_vector_from(ctx,input_cipher).ciphertext()[0]
                    pt_w=seal.Plaintext();encoder.encode(weights.tolist(),float(primes[1].value()),pt_w)
                    evaluator.multiply_plain_inplace(ct,pt_w);evaluator.rescale_to_next_inplace(ct)
                pt_b=seal.Plaintext();encoder.encode(bias.tolist(),ct.parms_id(),ct.scale,pt_b);evaluator.add_plain_inplace(ct,pt_b)
                if ct.size()!=2 or ct.coeff_modulus_size()!=1 or not ct.is_ntt_form() or ct.scale!=2**output_bits:
                    raise ValueError('实际 CKKS 输入表示与有限转换规格不一致')
                # 在 sealapi 模块生成等价副本，避开 TenSEAL 的 DynArray 返回类型绑定缺口。
                native_ct=seal.Ciphertext();evaluator.mod_switch_to(ct,ct.parms_id(),native_ct);ct=native_ct
                coefficients=ct.dyn_array()
                c0=np.array([coefficients.at(i) for i in range(N)],dtype=np.uint64)
                c1=np.array([coefficients.at(N+i) for i in range(N)],dtype=np.uint64)
            stages['affine_end_ns']=time.perf_counter_ns();transport.phase='私有密文乘积随机OT修正'
            if role=='C':
                correction=np.unpackbits(np.frombuffer(transport.receive_application(7),dtype=np.uint8),bitorder='little')[:N*40]
                field_share,encoded=product_send(sk,q,product_material[0],correction,ch.sid,native=native)
                transport.send_application(8,encoded)
            else:
                choices=((c1[:,None]>>np.arange(40,dtype=np.uint64)[None,:])&1).astype(np.uint8).ravel()
                correction=choices^product_material[1]
                transport.send_application(7,np.packbits(correction,bitorder='little').tobytes())
                field_share=product_receive(transport.receive_application(8),product_material[2],choices,ch.sid,q,native=native)
                field_share=(field_share+c0)%q
            product_rot.close();product_rot=None
            field_coeff=np.array(util.inverse_ntt_negacyclic_harvey([int(x) for x in field_share],ntt),dtype=np.uint64)
            # The GC interface requires canonical representatives in [0,q),
            # even when a native transform returns an equivalent lazy residue.
            noncanonical_coefficients=int(np.count_nonzero(field_coeff>=q))
            field_coeff%=np.uint64(q)
            stages['secret_product_ntt_end_ns']=time.perf_counter_ns();transport.phase='有限转换中心化GC'
            if not optimized:
                a_mask=secrets.token_bytes(N*16) if role=='S' else bytes(N*16)
                a_c,centre_gates=gc.centre(field_coeff,q,a_mask)
                a=a_c if role=='C' else a_mask
            else:
                flags_s=(np.frombuffer(secrets.token_bytes(2*N),dtype=np.uint8)&1).copy() if role=='S' else np.zeros(2*N,dtype=np.uint8)
                flags_c,centre_gates=gc.centre_flags(field_coeff,q,flags_s)
                flags=flags_c if role=='C' else flags_s
                stages['centre_compare_end_ns']=time.perf_counter_ns();transport.phase='有限转换中心化OT算术重分享'
                if role=='S':
                    d=flags^centre_material[1]
                    transport.send_application(7,np.packbits(d,bitorder='little').tobytes())
                    a=centre_receive(field_coeff,flags,q,centre_material[2],ch.sid,transport.receive_application(8))
                else:
                    d=np.unpackbits(np.frombuffer(transport.receive_application(7),dtype=np.uint8),bitorder='little')[:2*N]
                    a,encoded=centre_send(field_coeff,flags,q,centre_material[0],d,ch.sid)
                    transport.send_application(8,encoded)
                centre_rot.close();centre_rot=None
                stages['centre_reshare_end_ns']=time.perf_counter_ns()
            u=gc.public_decode(a,cosine,n)
            stages['centre_decode_end_ns']=time.perf_counter_ns();transport.phase='有限转换确定性取整GC'
            z_s=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy() if role=='S' else np.zeros(n,dtype=np.uint32)
            z_c,round_gates=gc.rounding(u,z_s,round_shift,optimized=optimized);z=z_c if role=='C' else z_s
            stages['conversion_end_ns']=time.perf_counter_ns()
            transport.phase='真实DCF与双向OT整数ReLU' if activation=='dcf_ot' else 'SCI整数ReLU'
            stages['relu_start_ns']=time.perf_counter_ns()
            if activation=='sci':
                y=activation_backend.relu(z)
                beta=None  # Author ABI exposes output shares, not sign shares.
            else:
                masked=(z+mask).astype(np.uint32)
                if role=='C':
                    transport.send_application(6,masked.tobytes());other=transport.receive_application(6)
                else:
                    other=transport.receive_application(6);transport.send_application(6,masked.tobytes())
                point=(masked+np.frombuffer(other,dtype='<u4')).astype(np.uint32)
                beta=DCF().evaluate(0 if role=='C' else 1,keys,prg,point,delta)
                pairs,random_choices,selected=relu_material
                transport.send_application(7,np.packbits(beta^random_choices,bitorder='little').tobytes())
                d=np.unpackbits(np.frombuffer(transport.receive_application(7),dtype=np.uint8),bitorder='little')[:n]
                own_pad=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
                messages=np.column_stack((beta.astype(np.uint32)*z-own_pad,(1-beta).astype(np.uint32)*z-own_pad)).astype(np.uint32)
                encoded=encode_ot(messages,pairs,d,ch.sid,0 if role=='C' else 1)
                transport.send_application(8,encoded)
                received=decode_ot(transport.receive_application(8),selected,beta,ch.sid,1 if role=='C' else 0)
                y=(received+own_pad).astype(np.uint32)
            stages['relu_end_ns']=time.perf_counter_ns();transport.phase='完整边界GC安全进位'
            q_s=(np.frombuffer(secrets.token_bytes(n),dtype=np.uint8)&1).copy() if role=='S' else np.zeros(n,dtype=np.uint8)
            q_c,carry_gates=gc.carry(y,q_s,optimized=optimized)
            stages['carry_end_ns']=time.perf_counter_ns();transport.phase='完整边界双密文回流'
            if role=='C':
                a=ts.ckks_vector(ctx_return,(y.astype(np.float64)/4096).tolist()).serialize()
                b=ts.ckks_vector(ctx_return,((1<<20)*q_c.astype(np.float64)).tolist()).serialize()
                transport.send_application(14,struct.pack('!II',len(a),len(b))+a+b)
            else:
                encoded=transport.receive_application(14);al,bl=struct.unpack_from('!II',encoded)
                if len(encoded)!=8+al+bl:raise ValueError('回流密文长度错误')
                a=ts.ckks_vector_from(ctx_return,encoded[8:8+al]);b=ts.ckks_vector_from(ctx_return,encoded[8+al:])
                returned=a+y.astype(np.float64)/4096-b*(1-2*q_s.astype(np.int64)).astype(np.float64)-(1<<20)*q_s.astype(np.float64)
                final_cipher=returned.serialize()
            online_end=time.perf_counter_ns()
            result={'role':role,'online_start_ns':online_start,'online_end_ns':online_end,'stages':stages,
                    'centre_and_gates':centre_gates,'round_and_gates':round_gates,'carry_and_gates':carry_gates,
                    'canonicalized_coefficients':noncanonical_coefficients,
                    'events':ch.events,'z_share_for_verifier':z.tobytes(),'y_share_for_verifier':y.tobytes(),
                    'beta_for_verifier':beta.tobytes() if beta is not None else None,'q_share_for_verifier':(q_c if role=='C' else q_s).tobytes()}
            # 以下仅为计时外独立正确性验收；从不交给另一个端点或 D，不写原始记录。
            if role=='C':
                result.update({'sk_ntt_for_verifier':sk.tobytes(),'private_return_context_for_verifier':ctx_return.serialize(save_secret_key=True,save_galois_keys=False,save_relin_keys=False),'input_encryption_ms':input_encryption_ms})
            else:
                result.update({'c0_for_verifier':c0.tobytes(),'c1_for_verifier':c1.tobytes(),'final_cipher_for_verifier':final_cipher,
                               'next_affine_cipher_for_verifier':(returned+0.03125).serialize()})
            control.send(result)
            if real:
                if control.recv()!='observe':raise ValueError('Missing timing-external observation barrier')
                if role=='C':
                    from good_event import inspect_cipher
                    observations=[inspect_cipher(ctx,encoded,f'input_column_{j}',n,2**REAL_INPUT_BITS)
                                  for j,encoded in enumerate(input_ciphers)]
                    observations += [inspect_cipher(ctx_return,encoded,label,n,ctx_return.global_scale)
                                     for label,encoded in [('return_A',a),('return_B',b)]]
                else:
                    observations=[{'stage':'affine_conversion_input',
                        'valid':bool(seal.is_valid_for(ct,native_context) and ct.scale==2**REAL_OUTPUT_BITS),
                        'scale':float(ct.scale),'modulus_bits':40,'ciphertext_size':ct.size(),
                        'ntt':ct.is_ntt_form(),'decryption_checked':'exact NTT decryption in independent verifier'}]
                control.send({'representation_observation':observations})
            if activation_backend:activation_backend.close();activation_backend=None
            gc.close();gc=None;transport.close();transport=None
            if relu_rot:relu_rot.close();relu_rot=None
            sock.close();sock=None
    except Exception:
        failure=traceback.format_exc()
        write_json(OUTPUT/f'diagnostics/full_worker_failure_{role}.json',{'role':role,'failure':failure})
        control.send({'role':role,'failure':failure,'failure_stage':transport.phase if transport else 'initialization'})
    finally:
        if activation_backend:activation_backend.close()
        if gc:gc.close()
        if transport:transport.close()
        for state in (product_rot,relu_rot,centre_rot):
            if state:state.close()
        if sock:sock.close()
        control.close();dealer.close()

class FullPair(EndpointPair):
    def __init__(self,variant='baseline',activation='dcf_ot'):
        if variant not in ('baseline','circuit','native'):raise ValueError('未知的优化条件')
        self.variant=variant
        if activation not in ('dcf_ot','sci'):raise ValueError('Unknown activation backend')
        self.activation=activation
        context=mp.get_context('spawn');links=[context.Pipe(duplex=False) for _ in range(2)]
        super().__init__(full_worker,[(p[0],) for p in links])
        parent,child=context.Pipe();self.dealer_control=parent
        self.dealer_process=context.Process(target=dealer_worker,args=(child,[p[1] for p in links]));self.dealer_process.start();child.close()
        for p in links:p[0].close();p[1].close()
        self.checked(self.dealer_control)
    def checked(self,p):
        if not p.poll(180):raise TimeoutError('完整有限边界端点超时（180秒固定上限）')
        item=p.recv()
        if 'failure' in item:
            error=RuntimeError(item['failure']);error.failure_stage=item.get('failure_stage')
            raise error
        return item
    def collect(self):
        from multiprocessing.connection import wait
        remaining={p:i for i,p in enumerate(self.pipes)};results=[None]*2
        while remaining:
            ready=wait(list(remaining),timeout=180)
            if not ready:raise TimeoutError('完整边界双端等待超时')
            for p in ready:
                i=remaining.pop(p);results[i]=self.checked(p)
        return results
    def run_full(self,n,rtt,seed,workload=None):
        import tenseal as ts
        from tenseal import sealapi
        cosine=cosine_table();q=sealapi.CoeffModulus.Create(N,[40,40,40])[0].value();proxy=DelayProxy(rtt)
        try:
            rng=np.random.default_rng(seed)
            x=rng.integers(-65536,65537,n).astype(np.float64)/65536
            x[:min(n,6)]=[0,1,-1,.25,-.25,.5][:min(n,6)]
            w=rng.choice(np.array([-7,-3,-1,1,3,7],dtype=np.float64),n)/8
            b=rng.integers(-4096,4097,n).astype(np.float64)/4096
            if workload is not None:
                if n!=len(workload['x_int']):raise ValueError('workload batch mismatch')
                x=workload['x_int'].astype('<f8')/4096
                w=workload['W_int'].astype('<f8')/4096
                b=workload['b_int'].astype('<f8')/4096
            public=self.identity_records[0]['ckks_public_contexts'];sid=secrets.token_bytes(16)
            for i,p in enumerate(self.pipes):
                request={'batch':n,'port':proxy.ports[i],'sid':sid,'ckks_public_contexts':public,'optimization':self.variant,'activation':self.activation}
                if workload is not None:request.update(load_mode='real_yolo_boundary',reduction_length=x.shape[1])
                if i==0:request['input']=x.tobytes()
                else:request.update({'weights':w.tobytes(),'bias':b.tobytes()})
                p.send(request)
            self.collect()
            if not proxy.ready.wait(10):raise TimeoutError('代理未就绪')
            for p in self.pipes:p.send('setup')
            setup=self.collect()
            if self.activation=='dcf_ot':self.dealer_control.send(n)
            for p in self.pipes:p.send('prepare')
            prep=self.collect()
            dealer=self.checked(self.dealer_control) if self.activation=='dcf_ot' else {
                'dealer_start_ns':min(t['preprocessing_start_ns'] for t in prep),'dcf_material_bytes':0}
            for p in self.pipes:p.send('online')
            out=self.collect()
            if workload is not None:
                for p in self.pipes:p.send('observe')
                observed=self.collect()
                for endpoint,observation in zip(out,observed):endpoint.update(observation)
            z=np.frombuffer(out[0]['z_share_for_verifier'],dtype='<u4')+np.frombuffer(out[1]['z_share_for_verifier'],dtype='<u4')
            y0=np.frombuffer(out[0]['y_share_for_verifier'],dtype='<u4');y1=np.frombuffer(out[1]['y_share_for_verifier'],dtype='<u4');y=y0+y1
            reference=finite_reference(np.frombuffer(out[1]['c0_for_verifier'],dtype='<u8'),np.frombuffer(out[1]['c1_for_verifier'],dtype='<u8'),
                                       np.frombuffer(out[0]['sk_ntt_for_verifier'],dtype='<u8'),q,cosine,n,
                                       shift=REAL_SHIFT if workload is not None else SHIFT,observe=workload is not None)
            if workload is not None:reference,observed_unrounded=reference
            expected=np.where(reference<(1<<31),reference,0).astype(np.uint32)
            beta=(np.frombuffer(out[0]['beta_for_verifier'],dtype=np.uint8)^np.frombuffer(out[1]['beta_for_verifier'],dtype=np.uint8)) if self.activation=='dcf_ot' else None
            carry=np.frombuffer(out[0]['q_share_for_verifier'],dtype=np.uint8)^np.frombuffer(out[1]['q_share_for_verifier'],dtype=np.uint8)
            wanted_carry=((y0.astype(np.uint64)+y1.astype(np.uint64))>>32).astype(np.uint8)
            verifier=ts.context_from(out[0]['private_return_context_for_verifier'],n_threads=1)
            decoded=np.array(ts.ckks_vector_from(verifier,out[1]['final_cipher_for_verifier']).decrypt())
            next_decoded=np.array(ts.ckks_vector_from(verifier,out[1]['next_affine_cipher_for_verifier']).decrypt())
            trace=trace_events(out[0]['events']+out[1]['events'],proxy.trace)
            pre=[t for t in trace if t['kind']==9];online=[t for t in trace if t['kind'] in (6,7,8,12,13,14)];link=[t for t in trace if t['kind'] not in (9,6,7,8,12,13,14)]
            row={'batch':n,'target_rtt_ms':rtt,'protocol':'真实分阶段有限Linear–ReLU完整边界',
                 'optimization_variant':self.variant,'internal_ring_bits':128,'centre_B2A128_OTs':0 if self.variant=='baseline' else 2*N,
                 'preprocessing_ms':(max(t['preprocessing_end_ns'] for t in prep)-min(prep[0]['preprocessing_start_ns'],dealer['dealer_start_ns']))/1e6,
                 'preprocessing_network_bytes':sum(t['length'] for t in pre),'dcf_material_bytes_static':dealer['dcf_material_bytes'],
                 'online_ms':(out[1]['online_end_ns']-out[0]['online_start_ns'])/1e6,'online_bytes':sum(t['length'] for t in online),
                 'cold_workflow_ms':(out[1]['online_end_ns']-setup[0]['setup_start_ns'])/1e6,
                 'online_dependency_batches':phase_depth(online),'online_messages':len(online),
                 'channel_setup_ms':(max(t['setup_end_ns'] for t in setup)-setup[0]['setup_start_ns'])/1e6,
                 'channel_setup_bytes':sum(t['length'] for t in link),'input_encryption_ms_separate':out[0]['input_encryption_ms'],
                 'conversion_errors':int(np.count_nonzero(z!=reference)),
                 'relu_errors':int(np.count_nonzero(y!=expected)),'sign_errors':int(np.count_nonzero(beta!=(reference<(1<<31)))) if beta is not None else None,
                 'carry_errors':int(np.count_nonzero(carry!=wanted_carry)),
                 'ckks_return_grid_errors':int(np.count_nonzero(np.rint(decoded*4096).astype(np.int64)!=expected.astype(np.int64))),
                 'ckks_return_max_abs_error':float(np.max(np.abs(decoded-expected.astype(np.float64)/4096))),
                 'next_affine_max_abs_error':float(np.max(np.abs(next_decoded-expected.astype(np.float64)/4096-.03125))),
                 'centre_and_gates':out[0]['centre_and_gates'],'round_and_gates':out[0]['round_and_gates'],'carry_and_gates':out[0]['carry_and_gates'],
                 'failures':0,'complete_boundary_measured':True,'conversion_implementation':'分阶段等价有限功能；不是论文原始整块GC实现',
                 'measurement_category':'真实构件连续实测' if not rtt else '模拟链路连续实测','timestamp':now()}
            row['canonicalized_coefficients']={t['role']:t['canonicalized_coefficients'] for t in out}
            # 两端的阶段经历时间含等待；不能称为纯计算时间或相加成墙钟总时延。
            stage_keys=['affine_end_ns','secret_product_ntt_end_ns','centre_decode_end_ns','conversion_end_ns','relu_end_ns','carry_end_ns']
            for endpoint in out:
                previous=endpoint['online_start_ns']
                for stage in stage_keys:
                    current=endpoint['stages'][stage]
                    row[f'{endpoint["role"]}_{stage.removesuffix("_end_ns")}_elapsed_ms']=(current-previous)/1e6
                    previous=current
                row[f'{endpoint["role"]}_cipher_return_elapsed_ms']=(endpoint['online_end_ns']-previous)/1e6
            # 按真实阶段重分类建链结束空确认；发送只计一次。
            setup_confirm=[t for t in online if t.get('protocol_stage')=='建链与消息调度']
            if setup_confirm:
                moved=sum(t['length'] for t in setup_confirm)
                row['online_bytes']-=moved;row['channel_setup_bytes']+=moved
                row['online_messages']-=len(setup_confirm)
                row['online_dependency_batches']=phase_depth([t for t in online if t not in setup_confirm])
            if workload is not None:
                from workloads.boundary_payload import verify_boundary
                row.update(verify_boundary(workload,z,y,beta,decoded))
                row.update(real_input_scale_bits=REAL_INPUT_BITS,conversion_scale_bits=REAL_OUTPUT_BITS,round_shift=REAL_SHIFT)
                row['integer_reference_errors']['carry']=row['carry_errors']
                from good_event import evaluate,inspect_cipher
                representation=out[0]['representation_observation']+out[1]['representation_observation']
                representation.append(inspect_cipher(verifier,out[1]['final_cipher_for_verifier'],'return_final',n))
                row['good_event']=evaluate(workload,observed_unrounded,REAL_SHIFT,representation,decoded)
            activation_trace=[t for t in trace if t.get('protocol_stage') in ('真实DCF与双向OT整数ReLU','SCI整数ReLU')]
            row.update(activation=self.activation,sign_check_available=beta is not None,
                       relu_only_online_ms=(max(t['stages']['relu_end_ns'] for t in out)-min(t['stages']['relu_start_ns'] for t in out))/1e6,
                       relu_only_online_bytes=sum(t['length'] for t in activation_trace),
                       relu_only_dependency_batches=phase_depth(activation_trace))
            return row,trace
        except Exception:
            write_json(OUTPUT/'diagnostics/full_failed_wire_metadata.json',
                       [{'meta':__import__('secure_channel').inspect_frame(t['frame'])} for t in proxy.trace])
            raise
        finally:proxy.close()
    def close(self):
        if hasattr(self,'dealer_control'):
            try:self.dealer_control.send(None)
            except (OSError,EOFError):pass
            self.dealer_process.join(timeout=2)
            if self.dealer_process.is_alive():self.dealer_process.terminate();self.dealer_process.join(timeout=2)
            self.dealer_control.close()
        super().close()

def run_full(out=None,smoke=False,variant=None):
    out=OUTPUT/'raw/full_boundary' if out is None else out
    out.mkdir(parents=True,exist_ok=True);cosine_table()
    variant=CONFIG.get('full_boundary_variant','baseline') if variant is None else variant
    rows=[];pair=FullPair(variant)
    write_json(out/'backend_manifest.json',{'integer_bits':32,'fractional_bits':12,'N':N,'p':P,'round_shift':SHIFT,
               'conversion_coeff_mod_bit_sizes':[40,40,40],'conversion_scale':2**30,'security_level':'SEAL TC128',
               'return_coeff_mod_bit_sizes':[60,54,54,50],'return_scale':'实际第三个素数的 binary64 表示',
               'source_sci_commit':'f24bf3e022dde3493cf0ffe3ebd92dd73936b734',
               'sci_dll_sha256':fingerprint(NATIVE_DIR/'shiyan_sci.dll'),
               'rot_dll_sha256':fingerprint(NATIVE_DIR/'shiyan_rot.dll'),
               'cosine_sha256':fingerprint(ROOT/'configs/finite_cosine_p40.npy'),
               'optimization_variant':variant,'internal_ring_bits':128,
               'scope':'单素数密文、实数槽位、合成对角仿射；两个公开 CKKS 上下文由同一 C 所有；不等于旧论文整块GC性能或完整YOLO',
               'separate_boundary':'身份与CKKS注册、输入加密在在线计时外；在线从上传输入密文至S保存回流密文；独立重构与写盘在计时外。'})
    if not smoke:write_csv(out/'calibration.csv',[x for rtt in (0,80) for x in calibrate(rtt)])
    try:
        for rtt in ([0] if smoke else [0,80]):
            n=64 if smoke else CONFIG['primary_batch']
            for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                try:
                    row,trace=pair.run_full(n,rtt,CONFIG['synthetic_seed']+i)
                    write_csv(out/f'trace_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                except Exception as e:
                    row={'batch':n,'target_rtt_ms':rtt,'failures':1,'failure_reason':str(e),'timestamp':now()}
                    pair.close();pair=FullPair(variant)
                row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],'synthetic_seed':CONFIG['synthetic_seed']+i})
                rows.append(row);write_csv(out/'trials.csv',rows)
                print(f'完整有限边界：批量{n}，目标往返{rtt}毫秒，试验{i+1}，失败{row["failures"]}',flush=True)
                if row['failures'] or any(row.get(k,0) for k in ('conversion_errors','relu_errors','sign_errors','carry_errors','ckks_return_grid_errors')):
                    raise RuntimeError('完整边界正确性或运行验收失败，停止此配置，原始记录保留')
    finally:pair.close()
    return rows

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from real_boundary_runner import add_load_arguments,run_real
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path)
    add_load_arguments(parser)
    args=parser.parse_args()
    if args.load_mode=='real_yolo_boundary':
        run_real(args.load_file,args.output or OUTPUT/'raw'/('real_boundary_'+time.strftime('%Y%m%d_%H%M%S')),args.resume)
    else:
        if args.load_file or args.resume:parser.error('--load-file/--resume require real_yolo_boundary')
        run_full(args.output or (OUTPUT/'raw/full_boundary_smoke' if args.smoke else None),args.smoke)
