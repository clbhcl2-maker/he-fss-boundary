from common import OUTPUT
"""精确有理数机制演示及独立 CKKS 数值观测；从不冒充安全转换。"""
import multiprocessing as mp
import secrets
import time
import traceback
from fractions import Fraction
import numpy as np
from common import ROOT,CONFIG,write_csv,write_json,now

def make_affine(seed,n):
    rng=np.random.default_rng(seed)
    xn=rng.integers(-(1<<18),1<<18,n,dtype=np.int64)
    wn=rng.choice(np.array([-7,-3,-1,1,3,7],dtype=np.int64),n)
    bn=rng.integers(-4096,4096,n,dtype=np.int64)
    exact=[Fraction(int(x)*int(w),65536*8)+Fraction(int(b),4096) for x,w,b in zip(xn,wn,bn)]
    return xn.astype(np.float64)/65536,wn.astype(np.float64)/8,bn.astype(np.float64)/4096,exact

def fractional(x):
    x=Fraction(x)
    return x-(x.numerator//x.denominator)

def ckks_server(pipe):
    try:
        import tenseal as ts
        public=pipe.recv_bytes()
        ctx=ts.context_from(public,n_threads=1)
        if ctx.is_private():
            raise ValueError('服务器数值测试环境不得持有客户端私钥')
        pipe.send({'ready':True})
        while True:
            request=pipe.recv()
            if request is None:
                return
            ciphertext,weights,biases=request
            vec=ts.ckks_vector_from(ctx,ciphertext)
            start=time.perf_counter_ns()
            affine=vec*weights+biases
            end=time.perf_counter_ns()
            masks=np.frombuffer(secrets.token_bytes(len(weights)*4),dtype='<u4').copy()
            masked=affine+(masks.astype(np.float64)/(1<<12)).tolist()
            pipe.send({'affine':affine.serialize(),'masked':masked.serialize(),
                       'mask_for_numeric_verifier':masks.tobytes(),'affine_ms':(end-start)/1e6})
    except Exception:
        pipe.send({'failure':traceback.format_exc()})
    finally:
        pipe.close()

def ckks_client(pipe):
    try:
        import tenseal as ts
        context=ts.context(ts.SCHEME_TYPE.CKKS,poly_modulus_degree=8192,
                           coeff_mod_bit_sizes=[60,40,40,60],n_threads=1)
        context.global_scale=2**40
        pipe.send({'ready':True,'public_context':context.serialize(save_public_key=True,
                       save_secret_key=False,save_galois_keys=False,save_relin_keys=True)})
        while True:
            request=pipe.recv()
            if request is None:
                return
            if request[0]=='encrypt':
                pipe.send(ts.ckks_vector(context,request[1]).serialize())
            else:
                pipe.send(ts.ckks_vector_from(context,request[1]).decrypt())
    except Exception:
        pipe.send({'failure':traceback.format_exc()})
    finally:
        pipe.close()

def receive(pipe):
    if not pipe.poll(30):
        raise TimeoutError('CKKS 数值观测进程超时')
    result=pipe.recv()
    if isinstance(result,dict) and 'failure' in result:
        raise RuntimeError(result['failure'])
    return result

def run_residual(outdir=None):
    out=OUTPUT/'raw/C2' if outdir is None else outdir
    rows=[]
    process_context=mp.get_context('spawn')
    pc,child=process_context.Pipe();client=process_context.Process(target=ckks_client,args=(child,))
    client.start();child.close()
    ps,child=process_context.Pipe();server=process_context.Process(target=ckks_server,args=(child,))
    server.start();child.close()
    try:
        status=receive(pc)
        ps.send_bytes(status['public_context'])
        receive(ps)
        for i in range(CONFIG['warmups']+CONFIG['repetitions']):
            seed=CONFIG['synthetic_seed']+i
            x,w,b,exact=make_affine(seed,CONFIG['primary_batch'])
            integers=[secrets.randbits(32) for _ in exact]
            ideal_errors=sum(fractional(v*(1<<12))!=fractional((v+Fraction(r,1<<12))*(1<<12))
                             for v,r in zip(exact,integers))
            pc.send(('encrypt',x.tolist()));encrypted=receive(pc)
            ps.send((encrypted,w.tolist(),b.tolist()));observed=receive(ps)
            pc.send(('decrypt',observed['affine']));before=np.array(receive(pc))
            pc.send(('decrypt',observed['masked']));after=np.array(receive(pc))
            masks=np.frombuffer(observed['mask_for_numeric_verifier'],dtype='<u4').astype(np.float64)
            exact_float=np.array([float(v) for v in exact])
            unmasked=after-masks/(1<<12)
            residue_before=np.mod(before*(1<<12),1)
            residue_after=np.mod(after*(1<<12),1)
            residue_difference=np.abs(residue_before-residue_after)
            circular_difference=np.minimum(residue_difference,1-residue_difference)
            row={'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],'batch':len(exact),
                 'seed':seed,'ideal_rational_fraction_errors':ideal_errors,
                 'ckks_affine_max_abs_error':float(np.max(np.abs(before-exact_float))),
                 'ckks_masked_unmask_max_abs_error':float(np.max(np.abs(unmasked-exact_float))),
                 'ckks_scaled_fraction_max_circular_difference':float(np.max(circular_difference)),
                 'ckks_affine_ms':observed['affine_ms'],'failures':0,'timestamp':now(),
                 'category_ideal':'理想数值演示','category_ckks':'真实构件数值观测',
                 'secure_conversion_executed':False}
            rows.append(row);write_csv(out/'trials.csv',rows)
            print(f'小数残差机制演示及 CKKS 数值观测：试验{i+1}',flush=True)
    except Exception as e:
        rows.append({'failures':1,'failure_reason':str(e),'timestamp':now(),'secure_conversion_executed':False})
        write_csv(out/'trials.csv',rows)
    finally:
        for pipe,process in ((pc,client),(ps,server)):
            try:
                pipe.send(None)
            except (EOFError,OSError):
                pass
            process.join(timeout=2)
            if process.is_alive():
                process.terminate();process.join(timeout=2)
            pipe.close()
    write_json(out/'scope.json',{
        '说明':'C 持有 CKKS 私钥，S 仅有公开上下文并执行对角仿射计算。完整结果密文仅为离线数值验收返回给 C；这不是论文的安全转换接口。',
        'parameters':{'poly_modulus_degree':8192,'coeff_mod_bit_sizes':[60,40,40,60], 'global_scale':2**40,'threads':1},
        '理想关系':'frac(2^f·u) = frac(2^f·(u+r/2^f))，r 为整数。',
        '安全转换':'尚未实现；不生成假安全电路份额。',
        '规定输入':'S 私有密文分量及独立整数输出份额；C 私有 CKKS 密钥。',
        '规定输出':'仅 C 的 32 位环整数份额；S 保留其输入输出份额。',
        '禁止输出':'取整前实数、残差、解密系数、完整整数及私钥。',
        '限制':'不据数值观测证明模型权重恢复、隐私、整链数值失败界或 DCF 联合密钥安全。'})
    return rows

if __name__=='__main__':
    run_residual()
