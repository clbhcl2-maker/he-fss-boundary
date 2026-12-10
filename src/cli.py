"""One entry point for retained protocol experiments and acceptance checks."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from common import ROOT,LOCAL,OUTPUT,CONFIG,environment,write_json,write_csv,now,experiment_sources,source_name,fingerprint,snapshot_sources,atomic_json
from statistics_tools import correct
SAMPLE=ROOT/'results/workloads/yolov8s_bus_model0_f12_verified.npz'

def origins():
    import psutil
    native=[x.path for x in psutil.Process().memory_maps() if Path(x.path).name.lower() in ('shiyan_dcf.dll','shiyan_rot.dll','shiyan_sci.dll')]
    modules={k:str(Path(v.__file__).resolve()) for k,v in sys.modules.items() if getattr(v,'__file__',None) and k.split('.')[0] in ('common','numpy','tenseal','pqcrypto','cryptography','native_backends','sci_backend','full_boundary_runner','integer_reference')}
    paths=list(modules.values())+native+[sys.prefix,sys.base_prefix]+sys.path
    for banned in os.environ.get('HEFSS_FORBIDDEN_ROOTS','').split(';'):
        if banned and any(os.path.normcase(str(p)).startswith(os.path.normcase(banned)) for p in paths):raise RuntimeError('Forbidden source path loaded: '+banned)
    return dict(python=sys.executable,base=sys.base_prefix,modules=modules,native=native)

def check(out,resume=False):
    from native_backends import validate_native
    from optimized_conversion import NativeProductPads
    from full_boundary_runner import FullPair
    from carry_return_runner import CarryReturnPair
    from sci_runner import SciPair
    from session_runner import EndpointPair
    from listening_demo import run_listening
    from residual_demo import run_residual
    from workloads.boundary_payload import load_boundary
    from compare_real_boundary import accepted
    out=Path(out)
    if out.exists() and not resume:raise FileExistsError('Use a new output directory or --resume')
    if resume and not (out/'check.json').is_file():raise FileNotFoundError('No check checkpoint to resume')
    out.mkdir(parents=True,exist_ok=True)
    sources=experiment_sources(True);hashes={source_name(p):fingerprint(p) for p in sources}
    state=out/'check.json'
    previous=json.loads(state.read_text(encoding='utf-8')) if state.exists() else dict(source_hashes=hashes,results={})
    if state.exists() and not resume:raise FileExistsError('Use a new output or --resume')
    if previous['source_hashes']!=hashes:raise ValueError('Check resume requires identical sources')
    if not state.exists():atomic_json(state,previous)
    def step(name,fn):
        if name in previous['results']:
            if previous['results'][name]['status']!='PASS':raise RuntimeError('Previous failed check retained: '+name)
            return
        atomic_json(out/'state.json',dict(status='RUNNING',step=name,resume=f'./run.ps1 check --output "{out}" --resume'))
        try:
            value=fn();previous['results'][name]=dict(status='PASS',value=value)
        except BaseException as exc:
            previous['results'][name]=dict(status='FAIL',error=repr(exc));atomic_json(state,previous);raise
        atomic_json(state,previous);print('PASS',name,flush=True)
    def tests():
        with (out/'pytest.log').open('w',encoding='utf-8') as log:
            run=subprocess.run([sys.executable,'-B','-m','pytest',str(ROOT/'tests'),'-q','--basetemp',str(out/'pytest-tmp')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if run.returncode:raise RuntimeError('Tests failed: '+str(out/'pytest.log'))
        return (out/'pytest.log').read_text(encoding='utf-8').strip().splitlines()[-1]
    def native():
        result=validate_native()
        if any(result[k] for k in ('dcf_errors','rot_errors','rot_correction_errors')):raise ValueError(result)
        return result
    step('native_dcf_rot',native)
    NativeProductPads()  # Load the real SCI DLL in the acceptance controller, too.
    step('tests',tests)
    def boundary(variant,activation='dcf_ot',payload=None,rtt=0):
        pair=FullPair(variant,activation)
        try:row,trace=pair.run_full(len(payload['x_int']) if payload else 64,rtt,CONFIG['synthetic_seed'],workload=payload)
        finally:pair.close()
        name=f"{'real' if payload else 'synthetic'}_{variant}_{activation}_{rtt}"
        if 'good_event' in row:row['good_event'].pop('coordinates',None)
        write_json(out/(name+'.json'),row);write_csv(out/(name+'_trace.csv'),trace)
        if not (accepted(row) if payload else correct(row)):raise RuntimeError('Protocol-output acceptance failed: '+name)
        if payload and row['good_event']['G'] is not True:raise RuntimeError('G predicate did not pass: '+name)
        return {k:row[k] for k in ('conversion_errors','relu_errors','carry_errors','ckks_return_grid_errors','online_bytes')}
    for variant in ('baseline','circuit','native'):step('boundary_'+variant,lambda v=variant:boundary(v))
    for optimized in (False,True):
        def carry(opt=optimized):
            pair=CarryReturnPair(opt)
            try:row,trace=pair.run_carry(64,0,CONFIG['synthetic_seed'])
            finally:pair.close()
            if not correct(row):raise ValueError(row)
            return row
        step('carry_'+str(optimized),carry)
    def sci():
        pair=SciPair()
        try:row,trace=pair.run_sci(64,0,CONFIG['synthetic_seed'])
        finally:pair.close()
        if not correct(row):raise ValueError(row)
        return row
    step('sci_primitive',sci)
    def channel(mode,ot=False):
        pair=EndpointPair()
        try:row,trace,frames=pair.run(mode,0,with_ot=ot,batch=64)
        finally:pair.close()
        if not correct(row):raise ValueError(row)
        return row
    for mode,ot in (('A1',False),('A2',False),('A2',True),('A3',True)):step('channel_'+mode+'_'+str(ot),lambda m=mode,o=ot:channel(m,o))
    old=CONFIG.copy();CONFIG.update(primary_batch=64,warmups=0,repetitions=1)
    try:
        def demo(fn,folder):
            rows=fn(out/folder)
            if not all(correct(row) for row in rows):raise ValueError(rows)
            return rows
        step('listening',lambda:demo(run_listening,'listening'))
        step('residual',lambda:demo(run_residual,'residual'))
    finally:CONFIG.clear();CONFIG.update(old)
    payload=load_boundary(SAMPLE)
    for activation in ('dcf_ot','sci'):
        for rtt in (0,80):step('real_'+activation+'_'+str(rtt),lambda a=activation,t=rtt:boundary('native',a,payload,t))
    def trace_integrity():
        import csv
        from sci_runner import phase_depth
        checked=0
        for trace_path in out.glob('*_trace.csv'):
            row=json.loads(trace_path.with_name(trace_path.name.replace('_trace.csv','.json')).read_text(encoding='utf-8'))
            with trace_path.open(encoding='utf-8-sig',newline='') as f:trace=list(csv.DictReader(f))
            assert len({x['event'] for x in trace})==len(trace)
            assert all(int(x['length'])==int(x['initialization_bytes'])+int(x['online_bytes']) for x in trace)
            assert all(int(x['proxy_forwarded_ns'])>=int(x['proxy_received_ns']) for x in trace)
            online=[x for x in trace if int(x['kind']) in (6,7,8,12,13,14) and x['protocol_stage']!='建链与消息调度']
            assert sum(int(x['length']) for x in online)==row['online_bytes']
            assert phase_depth(online)==row['online_dependency_batches']
            forbidden={'private_key','secret_key','session_key','rot_materials','input_share','output_share'}
            assert not forbidden.intersection(row)
            assert not any(k.endswith('_for_verifier') for k in row)
            checked+=1
        assert checked==7
        return dict(traces=checked,bytes_and_dependencies_verified=True)
    step('trace_integrity',trace_integrity)
    step('runtime_origins',origins)
    atomic_json(out/'state.json',dict(status='COMPLETE',category='migration functional validation; not formal performance',steps=len(previous['results']),completed_at=now()))
    print('All functional checks completed:',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',choices=['check','real','good-event','synthetic','relu','channel','demos','stats','extract']);p.add_argument('--output',type=Path);p.add_argument('--load-file',type=Path,default=SAMPLE);p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--plot',action='store_true');p.add_argument('--input',type=Path);p.add_argument('--functional',action='store_true')
    args,remaining=p.parse_known_args()
    if args.experiment=='extract':
        from workloads.yolo_boundary import main as extract
        sys.argv=[sys.argv[0]]+remaining+(['--output',str(args.output)] if args.output else []);extract();return
    if remaining:p.error('Unknown arguments: '+' '.join(remaining))
    out=args.output or OUTPUT/(args.experiment+'_'+time.strftime('%Y%m%d_%H%M%S'))
    if args.experiment=='check':check(out,args.resume)
    elif args.experiment=='real':
        from compare_real_boundary import run
        run(args.load_file,out,args.resume,args.check_only)
    elif args.experiment=='good-event':
        from run_good_event import run
        args.output=out;run(args)
        rows=[json.loads(x.read_text()) for x in (out/'trials').glob('*.json')]
        if not all(correct(row) for row in rows):raise RuntimeError('G observations saved, but protocol-output acceptance failed; inspect integer_reference_errors.')
    elif args.experiment=='synthetic':
        if out.exists() and not args.resume:raise FileExistsError(out)
        if args.resume and not (out/'manifest.json').is_file():raise FileNotFoundError('No synthetic manifest to resume')
        from run_gc_optimization import run_full_variants,run_carry_variants
        out.mkdir(parents=True,exist_ok=True);sources=experiment_sources(True)
        frozen={source_name(x):fingerprint(x) for x in sources}
        if (out/'manifest.json').exists():
            previous=json.loads((out/'manifest.json').read_text())
            if not args.resume or previous['source_hashes']!=frozen or previous.get('functional_only')!=args.smoke or previous.get('configuration')!=CONFIG:raise ValueError('Use a new output directory or resume identical sources/configuration/mode')
        snapshot_sources(out,sources)
        write_json(out/'manifest.json',dict(source_hashes={source_name(x):fingerprint(x) for x in sources},environment=environment(),configuration=CONFIG.copy(),functional_only=args.smoke,category='functional check only' if args.smoke else 'new repeated measurements'))
        run_full_variants(out,args.smoke);run_carry_variants(out,args.smoke)
    elif args.experiment=='relu':
        if args.resume:p.error('This experiment uses a new output directory, not --resume')
        if out.exists():raise FileExistsError(out)
        from relu_runner import run_b
        from sci_runner import run_sci
        if args.smoke:CONFIG.update(warmups=0,repetitions=1)
        rows=run_b(out/'dcf_ot',args.smoke)+run_sci(out/'sci',args.smoke)
        if not all(correct(row) for row in rows):raise RuntimeError('ReLU check failed; records retained')
    elif args.experiment=='channel':
        if args.resume:p.error('This experiment uses a new output directory, not --resume')
        if out.exists():raise FileExistsError(out)
        from session_runner import run_a
        from ot_schedule_runner import run_ot_schedule
        if args.smoke:CONFIG.update(warmups=0,repetitions=1)
        rows=run_a(out/'A')+run_ot_schedule(out/'A_OT',args.smoke)
        if not all(correct(row) for row in rows):raise RuntimeError('Channel check failed; records retained')
    elif args.experiment=='demos':
        if args.resume:p.error('This experiment uses a new output directory, not --resume')
        if out.exists():raise FileExistsError(out)
        from listening_demo import run_listening
        from residual_demo import run_residual
        if args.smoke:CONFIG.update(primary_batch=64,warmups=0,repetitions=1)
        rows=run_listening(out/'C1')+run_residual(out/'C2')
        if not all(correct(row) for row in rows):raise RuntimeError('Demonstration check failed; records retained')
    elif args.experiment=='stats':
        from statistics_tools import summarize
        if not args.input:p.error('--input is required')
        summarize(args.input,args.functional,args.plot)

if __name__=='__main__':main()
