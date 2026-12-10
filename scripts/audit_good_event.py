"""Offline audit of exact G predicates and immutable coordinate files."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import fingerprint,write_json
from compare_real_boundary import accepted
from workloads.boundary_payload import load_boundary


def audit(out):
    frozen=json.loads((out/'manifest.json').read_text(encoding='utf-8'))['frozen']
    for path,digest in frozen['source_hashes'].items():
        assert fingerprint(out/'source_snapshot'/path)==digest,path
    assert fingerprint(Path(frozen['load_file']))==frozen['load_sha256']
    payload=load_boundary(frozen['load_file'])
    accum=(payload['x_int'].astype(object)*payload['W_int'].astype(object)).sum(1)+payload['b_int'].astype(object)*4096
    groups=Counter();true_groups=Counter();all_details=0;formal_details=0
    for path in sorted((out/'trials').glob('*.json')):
        trial=json.loads(path.read_text(encoding='utf-8'))
        assert accepted(trial), f'Protocol-output mismatch retained: {path}'
        assert 'coordinate_file' in trial, f'Observation missing; inspect failed/unknown run: {path}'
        detail_path=out/trial['coordinate_file']
        assert fingerprint(detail_path)==trial['coordinate_sha256']
        coordinates=json.loads(gzip.decompress(detail_path.read_bytes()))
        observation=trial['good_event']
        counts=Counter()
        invalid=set()
        for item in observation['representation_checks']:
            if not item['valid']:invalid.update(item.get('affected_indices',range(len(accum))))
        assert len(coordinates)==len(accum)
        for j,entry in enumerate(coordinates):
            assert entry['index']==j
            a=int(accum[j]);t=int(payload['z_int'][j]);u=int(entry['actual_decode_numerator'])
            reference=Fraction(a,4096)
            actual=Fraction(u,1<<frozen['shift'])
            epsilon=actual-reference
            mu=Fraction(1,2)-abs(reference-t)
            expected={'representation':j not in invalid,'signed_range':-(1<<31)<=t<(1<<31),
                      'margin':abs(epsilon)<mu}
            assert entry['conditions']==expected,(path,j)
            assert entry['reference_integer']==t and entry['reference_accumulator']==str(a)
            assert epsilon==Fraction(int(entry['difference_numerator']),1<<frozen['shift'])
            assert mu==Fraction(int(entry['margin_numerator_same_denominator']),1<<frozen['shift'])
            for key,passed in expected.items():counts[key]+=not passed
        assert dict(counts)==observation['failed_elements_by_condition']
        assert observation['G']==(not any(counts.values()))
        all_details+=len(coordinates)
        if not trial['warmup']:
            formal_details+=len(coordinates)
            key=(trial['activation'],trial['target_rtt_ms'])
            groups[key]+=1
            true_groups[key]+=observation['G']
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    for group in summary['groups']:
        key=(group['activation'],group['target_rtt_ms'])
        assert groups[key]==group['formal_runs']==frozen['repetitions']
        assert true_groups[key]==group['G_true_runs']
    result={'status':'PASS','source_snapshots_verified':True,'coordinate_hashes_verified':True,
            'rational_predicates_independently_verified':True,'protocol_output_consistency_verified':True,'all_coordinate_instances':all_details,
            'formal_coordinate_instances':formal_details,
            'groups':{f'{k[0]}/{k[1]}':{'formal_runs':v,'G_true_runs':true_groups[k]} for k,v in groups.items()}}
    write_json(out/'audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    audit(parser.parse_args().output.resolve())
