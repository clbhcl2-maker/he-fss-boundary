from common import source_name
"""Measured two-path comparison on one immutable public YOLO boundary."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import json
import statistics
import time
import traceback
from pathlib import Path
from common import (ROOT, environment, fingerprint, now, write_csv, atomic_json,
                    experiment_sources, snapshot_sources, pin_pair)
from full_boundary_runner import FullPair, REAL_INPUT_BITS, REAL_OUTPUT_BITS, REAL_SHIFT
from transport import calibrate
from workloads.boundary_payload import load_boundary,validate_ckks_domain

SCHEMES={'dcf_ot':'本文方案','sci':'SCI 朴素拼接'}


def accepted(row):
    if row.get('failures',1):return False
    keys=('conversion_errors','relu_errors','carry_errors','ckks_return_grid_errors')
    if any(row[k] for k in keys):return False
    if row.get('sign_check_available') and row['sign_errors']:return False
    errors=row['integer_reference_errors']
    return all(errors[k]==0 for k in ('conversion','relu','carry','return')) and errors.get('sign') in (None,0)


def statistics_rows(rows):
    result=[]
    for scope,prefix in [('full_boundary',''),('relu_only','relu_only_')]:
        for scheme in SCHEMES:
            for rtt in (0,80):
                samples=[r for r in rows if r['activation']==scheme and r['target_rtt_ms']==rtt and not r['warmup']]
                if len(samples)!=20 or not all(accepted(r) for r in samples):
                    raise ValueError(f"Incomplete/failed formal group: {scope}/{scheme}/{rtt}, n={len(samples)}")
                item={'scope':scope,'scheme':SCHEMES[scheme],'batch':samples[0]['batch'],
                      'target_rtt_ms':rtt,'samples':20,'category':'Measured'}
                for output,key,scale in [
                    ('online_ms',prefix+'online_ms',1),
                    ('online_KiB',prefix+'online_bytes',1/1024),
                    ('dependency_batches',('online_dependency_batches' if not prefix else 'relu_only_dependency_batches'),1)]:
                    values=[float(r[key])*scale for r in samples]
                    item[output+'_mean']=statistics.mean(values)
                    item[output+'_sample_sd']=statistics.stdev(values)
                result.append(item)
    return result


def report(out,rows):
    summary=statistics_rows(rows)
    atomic_json(out/'statistics.json',summary)
    write_csv(out/'statistics.csv',summary)
    text=['# 真实 YOLOv8 Conv+ReLU 边界对比','',
          'Measured：同一 NPZ 的4096个输出，每项27个乘积；每方案、每RTT均5次预热后20次正式测量。均值 ± 样本标准差（ddof=1）。',
          '两条路径均逐次通过整数参考验收。本文方案的独立符号份额检查为0；SCI作者ABI不输出符号份额，独立符号检查未测量，ReLU输出已完整验证。',
          '','| 口径 | 方案 | 批量 | 本机 ms | RTT80 ms | 本机 KiB | RTT80 KiB | 本机依赖批次 | RTT80依赖批次 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope in ('full_boundary','relu_only'):
        for scheme in SCHEMES.values():
            pair=[next(r for r in summary if r['scope']==scope and r['scheme']==scheme and r['target_rtt_ms']==t) for t in (0,80)]
            def fmt(r,k):return f"{r[k+'_mean']:.3f} ± {r[k+'_sample_sd']:.3f}"
            cells=[('完整边界' if scope=='full_boundary' else '仅ReLU阶段'),scheme,str(pair[0]['batch'])]
            for key in ('online_ms','online_KiB','dependency_batches'):
                cells.extend(fmt(r,key) for r in pair)
            text.append('| '+' | '.join(cells)+' |')
    text.extend(['',
        '完整边界：C开始上传加密输入至S完成回流密文内存序列化。注册、输入加密、预处理、磁盘写盘和独立验收不计入。',
        '仅ReLU阶段：同一次完整运行中，两端最早进入激活到最晚完成激活的墙钟跨度；只统计该阶段实际发送帧，排除仿射、转换、进位和回流。不是另一次独立原语跑分，也不是完整边界耗时相减估算。',
        '字节与依赖关系来自既有 trace_events / phase_depth；含帧长、认证字段、nonce、tag，不含TCP/IP头。KiB=1024字节。RTT80是延迟代理仿真，非真实广域网。',
        '固定CPU亲和性，每次只驻留一对端点，条件内方案顺序轮换；每次新建端点并使用新的密码学随机材料。',
        f'真实负载精度配置：输入2^{REAL_INPUT_BITS}、权重q_drop/64、转换输入2^{REAL_OUTPUT_BITS}、取整shift={REAL_SHIFT}；k32/f12/p40及[40,40,40]模数链不变。两条路径使用相同参数。原synthetic配置未改变。',
        '表格仅代表单个真实卷积抽样输出边界，不代表整网YOLO；原模型SiLU未替换。原始逐次记录、轨迹、预热数据和来源哈希均随目录保存。'])
    (out/'comparison.md').write_text('\n\n'.join(text[:5])+'\n'+'\n'.join(text[5:])+'\n',encoding='utf-8')
    return summary


def run(path,out,resume=False,check_only=False):
    out=Path(out).resolve()
    if out.exists() and not resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    payload=load_boundary(path)
    sources=experiment_sources(include_sci_source=True)
    frozen={'workload':payload['path'],'workload_sha256':payload['sha256'],
            'source_hashes':{source_name(p):fingerprint(p) for p in sources},
            'warmups':0 if check_only else 5,'repetitions':1 if check_only else 20,
            'rtts_ms':[0,80],'schemes':list(SCHEMES),'batch':len(payload['x_int']),
            'input_bits':REAL_INPUT_BITS,'output_bits':REAL_OUTPUT_BITS,'shift':REAL_SHIFT,
            'reference':'exact Q12 dot products, half-away rounding; original float reference also retained',
            'randomness':'fixed public NPZ; fresh secure randomness, no reusable secret seeds',
            'check_only':check_only,'scope':'full boundary plus embedded ReLU stage; only activation backend differs'}
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))['frozen']!=frozen:
            raise ValueError('Cannot resume: frozen code/data/configuration differs')
    else:
        atomic_json(manifest,{'frozen':frozen,'environment':environment(),'started_at':now()})
        snapshot_sources(out,sources)
    atomic_json(out/'domain_preflight.json',validate_ckks_domain(payload,REAL_OUTPUT_BITS))
    if not (out/'calibration.csv').exists():
        write_csv(out/'calibration.csv',[r for t in (0,80) for r in calibrate(t)])
    try:
        for rtt in (0,80):
            for i in range(frozen['warmups']+frozen['repetitions']):
                for scheme in (('dcf_ot','sci') if i%2==0 else ('sci','dcf_ot')):
                    name=f'{scheme}_rtt{rtt}_trial{i:02d}'
                    trial_path=out/'trials'/(name+'.json')
                    if trial_path.exists():
                        if not accepted(json.loads(trial_path.read_text(encoding='utf-8'))):
                            raise RuntimeError(f'Existing failed trial retained: {trial_path}')
                        continue
                    atomic_json(out/'state.json',{'status':'RUNNING','active_trial':name,'timestamp':now(),
                                'resume_command':f'--load-file "{path}" --output "{out}" --resume'+(' --check-only' if check_only else '')})
                    pair=None
                    try:
                        pair=FullPair('native',activation=scheme);affinity=pin_pair(pair)
                        row,trace=pair.run_full(len(payload['x_int']),rtt,0,workload=payload)
                        write_csv(out/'traces'/(name+'.csv'),trace)
                        row.update(affinity=affinity,run_index=i,warmup=i<frozen['warmups'],
                                   trial=i-frozen['warmups'],measurement_category='Measured')
                    except Exception:
                        row={'failures':1,'failure_reason':traceback.format_exc(),'activation':scheme,
                             'target_rtt_ms':rtt,'run_index':i,'warmup':i<frozen['warmups']}
                    finally:
                        if pair:pair.close()
                    row['accepted']=accepted(row)
                    atomic_json(trial_path,row)
                    print(f"{name}: accepted={row['accepted']}, full={row.get('online_ms')} ms, relu={row.get('relu_only_online_ms')} ms, integer_errors={row.get('integer_reference_errors')}",flush=True)
                    if not row['accepted']:raise RuntimeError(f'Acceptance failed; detailed values: {trial_path}')
        rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'trials').glob('*.json'))]
        if not check_only:report(out,rows)
        atomic_json(out/'state.json',{'status':'CHECK_PASSED' if check_only else 'COMPLETE',
                                     'timestamp':now(),'trials':len(rows),'all_accepted':True})
    except Exception:
        atomic_json(out/'state.json',{'status':'FAILED','timestamp':now(),'failure':traceback.format_exc()})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--load-file',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true',help='One acceptance run per condition; no performance statistics')
    args=parser.parse_args()
    run(args.load_file,args.output,args.resume,args.check_only)
