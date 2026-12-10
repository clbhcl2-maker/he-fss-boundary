"""Audit saved measurements without rerunning cryptographic experiments."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import write_json,fingerprint,ROOT
from compare_real_boundary import statistics_rows,accepted
from sci_runner import phase_depth


def audit(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest['frozen']['source_hashes'].items():
        assert fingerprint(out/'source_snapshot'/name)==digest,name
    assert fingerprint(Path(manifest['frozen']['workload']))==manifest['frozen']['workload_sha256']
    frozen=manifest['frozen']
    warmups=frozen['warmups']; repetitions=frozen['repetitions']
    rows=[]
    for path in sorted((out/'trials').glob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        assert accepted(row),path
        assert not any('_for_verifier' in key for key in row),path
        with (out/'traces'/(path.stem+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
            trace=list(csv.DictReader(stream))
        online=[t for t in trace if int(t['kind']) in (6,7,8,12,13,14) and t['protocol_stage']!='建链与消息调度']
        relu=[t for t in trace if t['protocol_stage'] in ('真实DCF与双向OT整数ReLU','SCI整数ReLU')]
        assert len({t['event'] for t in trace})==len(trace),path
        assert sum(int(t['length']) for t in online)==row['online_bytes'],path
        assert sum(int(t['length']) for t in relu)==row['relu_only_online_bytes'],path
        assert phase_depth(online)==row['online_dependency_batches'],path
        assert phase_depth(relu)==row['relu_only_dependency_batches'],path
        rows.append(row)
    assert len(rows)==4*(warmups+repetitions)
    groups={}
    for scheme in ('dcf_ot','sci'):
        for rtt in (0,80):
            group=[r for r in rows if r['activation']==scheme and r['target_rtt_ms']==rtt]
            assert sum(r['warmup'] for r in group)==warmups
            assert sum(not r['warmup'] for r in group)==repetitions
            groups[f'{scheme}/{rtt}']={'warmups':warmups,'formal':repetitions}
    if not frozen['check_only']:
        assert statistics_rows(rows)==json.loads((out/'statistics.json').read_text(encoding='utf-8'))
    result={'status':'PASS','trials':len(rows),'groups':groups,'trace_checks':'all bytes and dependency depths match',
            'snapshot_hashes_verified':True,'statistics_verified':not frozen['check_only'], 'functional_check_only':frozen['check_only'],
            'total_canonicalized_coefficients':sum(sum(r['canonicalized_coefficients'].values()) for r in rows),
            'max_float_relu_error':max(r['float_relu_max_abs_error'] for r in rows),
            'max_fixed_relu_error':max(r['fixed_relu_max_abs_error'] for r in rows)}
    write_json(out/'audit.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    audit(parser.parse_args().output.resolve())
