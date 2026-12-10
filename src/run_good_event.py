from common import source_name
"""Resumable observation experiment; G never changes protocol execution."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import gzip
import json
import traceback
from pathlib import Path
from common import (ROOT,now,fingerprint,environment,write_csv,atomic_json,
                    experiment_sources,snapshot_sources,pin_pair)
from full_boundary_runner import FullPair,REAL_SHIFT,REAL_INPUT_BITS,REAL_OUTPUT_BITS
from workloads.boundary_payload import load_boundary

DEFINITION = 'Strict exact integer margin: abs(U-acc*2^(shift-12)) < (2048-abs(acc-4096*t))*2^(shift-12); G predicates are separate from protocol-output correctness.'


def save_coordinates(path,coordinates):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    data=json.dumps(coordinates,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    temporary.write_bytes(gzip.compress(data,mtime=0))
    os.replace(temporary,path)


def summarize(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))['frozen']
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'trials').glob('*.json'))]
    groups=[]
    for scheme in manifest['schemes']:
        for rtt in manifest['rtts_ms']:
            group=[r for r in rows if r['activation']==scheme and r['target_rtt_ms']==rtt and not r['warmup']]
            counts={key:sum(r.get('good_event',{}).get('failed_elements_by_condition',{}).get(key,0)
                            for r in group) for key in ('representation','signed_range','margin')}
            item={'activation':scheme,'target_rtt_ms':rtt,'formal_runs':len(group),
                  'expected_formal_runs':manifest['repetitions'],
                  'G_true_runs':sum(r.get('good_event',{}).get('G') is True for r in group),
                  'G_false_runs':sum(r.get('good_event',{}).get('G') is False for r in group),
                  'G_unknown_runs':sum(r.get('good_event',{}).get('G') is None for r in group),
                  'observed_coordinate_instances':sum(r.get('good_event',{}).get('elements',0) for r in group),
                  'unique_coordinates_per_run':manifest['batch'],
                  'failed_coordinate_instances_by_condition':counts,
                  'unknown_coordinate_instances_by_condition':{key:sum(r.get('good_event',{}).get('unknown_elements_by_condition',{}).get(key,0)
                                                                       for r in group) for key in counts},
                  'failed_runs_by_condition':{key:sum(r.get('good_event',{}).get('conditions',{}).get(key) is False
                                                    for r in group) for key in counts}}
            item['complete']=len(group)==manifest['repetitions']
            groups.append(item)
    result={'category':'Measured','scope':'one selected Conv+BN/ReLU boundary, including return; not full YOLO',
            'reference':'exact rational affine on NPZ x_int,W_int,b_int / 4096; not original unquantized weights',
            'definition':'abs(2^f * epsilon_tot) < mu, strict exact-integer comparison',
            'groups':groups,'total_trials_including_warmups':len(rows),
            'all_formal_complete':all(g['complete'] for g in groups)}
    atomic_json(out/'summary.json',result)
    lines=['# 好事件 G 观测报告','',
           '按论文第6.2节式(6-3)/(6-4)、命题4与第6.6节定义。所有观测发生在两端在线结束后的独立验收阶段；不向协议参与端反馈G，不改协议参数、输入、计算或输出。','',
           '| 激活路径 | RTT ms | 正式次数 | G成立 | G失败 | 未能判定 | 条件1失败元素 | 条件2失败元素 | 条件3失败元素 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    claims=[]
    for g in groups:
        c=g['failed_coordinate_instances_by_condition']
        lines.append(f"| {g['activation']} | {g['target_rtt_ms']} | {g['formal_runs']} | {g['G_true_runs']} | {g['G_false_runs']} | {g['G_unknown_runs']} | {c['representation']} | {c['signed_range']} | {c['margin']} |")
        if g['complete'] and g['G_true_runs']==g['formal_runs']:
            claims.append(f"{g['activation']} / RTT {g['target_rtt_ms']} ms：G 在全部 {g['formal_runs']} 次运行、{g['observed_coordinate_instances']} 个元素观测上成立（每次 {g['unique_coordinates_per_run']} 个坐标）。")
    lines+=['']+['\n'+claim+'\n' for claim in claims]
    lines.extend(['',
        '条件1：实际输入、回流A/B、最终回流的SEAL表示/尺度/解密检查，以及仿射密文表示检查和实际有限解密。无异常/非有限解码；这不是针对所有合法输入的有效域证明。',
        '条件2：参考整数 t=RN_away(acc/4096) 位于 [-2^31,2^31)，acc=sum(x_int*W_int)+4096*b_int。',
        '条件3：实际电路取整前grid值为U/2^shift，参考grid值为acc/4096。比较 |U-acc*2^(shift-12)| < (2048-|acc-4096*t|)*2^(shift-12)。全部使用任意精度整数；显示浮点值仅供阅读，不用于判定。μ=0（精确半整数）即使取整一致也不满足严格条件。',
        '当前层的回流误差单独保存，不能替代本层取整前ε_tot；仅在有后续层时才经后续仿射进入下一层扰动。此处只有一个抽样真实边界，不能声称完整YOLO各层G成立。',
        'coordinates/ 的压缩JSON保存每个运行每个坐标的参考值、实际值、余量、总扰动和精确分子；trials/ 保存条件计数与全部失败元素。异常试验保留，未观测条件标为未知而非通过。数字仅用于公开基准的本地独立验收，不新增在线公开消息或保存密钥/份额。',
        '旧性能试验未记录取整前精确值，不能追认其G。当前新批次使用相同冻结协议参数，但不与旧性能统计合并。',
        '成功次数是该固定负载的观测结果，不能据此推导论文要求的全有效域统一坏事件概率界。',
        '定义直接保存在本批 manifest.json；三个观测谓词不代替协议输出一致性检查。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def _run(args):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    payload=load_boundary(args.load_file)
    sources=experiment_sources()
    frozen={'load_file':payload['path'],'load_sha256':payload['sha256'],'batch':len(payload['x_int']),
            'schemes':['dcf_ot','sci'],'rtts_ms':[0,80],'warmups':0 if args.check_only else 5,
            'repetitions':1 if args.check_only else 20,'check_only':args.check_only,
            'scale_input_bits':REAL_INPUT_BITS,'scale_conversion_bits':REAL_OUTPUT_BITS,'shift':REAL_SHIFT,
            'k':32,'f':12,'cosine_p':40,'modulus_bits':[40,40,40],
            'source_hashes':{source_name(p):fingerprint(p) for p in sources},
            'definition':DEFINITION,
            'randomness':'same fixed public workload; independent secure cryptographic randomness each run',
            'observation':'after both online_end timestamps, offline verifier only; G not an execution gate'}
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))['frozen']!=frozen:
            raise ValueError('Resume rejected: source/data/configuration changed; retain old batch')
    else:
        atomic_json(manifest,{'frozen':frozen,'environment':environment(),'started_at':now()})
        snapshot_sources(out,sources)
    try:
        for rtt in frozen['rtts_ms']:
            for i in range(frozen['warmups']+frozen['repetitions']):
                for scheme in (frozen['schemes'] if i%2==0 else list(reversed(frozen['schemes']))):
                    name=f'{scheme}_rtt{rtt}_trial{i:02d}'
                    path=out/'trials'/(name+'.json')
                    if path.exists():
                        saved=json.loads(path.read_text(encoding='utf-8'))
                        detail=saved.get('coordinate_file')
                        if detail and fingerprint(out/detail)!=saved['coordinate_sha256']:
                            raise ValueError(f'Corrupt coordinate record: {name}')
                        continue
                    atomic_json(out/'state.json',{'status':'RUNNING','active_trial':name,'timestamp':now(),
                        'resume_command':f'./run_good_event.ps1 -Output "{out}" -Resume'+(' -CheckOnly' if args.check_only else '')})
                    pair=None
                    try:
                        pair=FullPair('native',activation=scheme);affinity=pin_pair(pair)
                        row,trace=pair.run_full(len(payload['x_int']),rtt,0,workload=payload)
                        write_csv(out/'traces'/(name+'.csv'),trace)
                        detail=Path('coordinates')/(name+'.json.gz')
                        save_coordinates(out/detail,row['good_event'].pop('coordinates'))
                        row.update(coordinate_file=detail.as_posix(),coordinate_sha256=fingerprint(out/detail),affinity=affinity)
                    except Exception as exc:
                        from good_event import incomplete_observation
                        row={'failures':1,'failure_reason':traceback.format_exc(),
                             'good_event':incomplete_observation(payload,exc,getattr(exc,'failure_stage',None))}
                    finally:
                        if pair:pair.close()
                    row.update(activation=scheme,target_rtt_ms=rtt,run_index=i,warmup=i<frozen['warmups'],
                               trial=i-frozen['warmups'],timestamp=now())
                    atomic_json(path,row)
                    print(name, 'G=',row['good_event']['G'],
                          row['good_event'].get('failed_elements_by_condition',row.get('failure_reason')),flush=True)
                    summarize(out)
        result=summarize(out)
        atomic_json(out/'state.json',{'status':'COMPLETE','timestamp':now(),
                     'formal_groups':result['groups'],'all_formal_complete':result['all_formal_complete']})
    except BaseException:
        atomic_json(out/'interruption.json',{'timestamp':now(),'exception':traceback.format_exc(),
                     'recovery':'Run the same command with --resume; completed trials remain immutable.'})
        raise


def run(args):
    """OS-owned lock releases on process exit/crash; stale files do not block resume."""
    import msvcrt
    out=args.output.resolve()
    if out.exists() and not args.resume:
        raise FileExistsError('Use --resume or a new directory: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise RuntimeError('This output is already being written by a live runner; do not start a duplicate.') from exc
        try:_run(args)
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--load-file',type=Path,default=ROOT/'results/workloads/yolov8s_bus_model0_f12_verified.npz')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
