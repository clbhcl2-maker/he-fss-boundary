from common import source_name
"""Resumable real-boundary acceptance, separate from historical experiments."""
import json
from pathlib import Path
import traceback
from common import ROOT, now, fingerprint, write_csv, atomic_json, experiment_sources, pin_pair


def add_load_arguments(parser):
    parser.add_argument('--load-mode', choices=['synthetic', 'real_yolo_boundary'], default='synthetic')
    parser.add_argument('--load-file', type=Path)
    parser.add_argument('--resume', action='store_true')


def run_real(path, out, resume=False):
    from workloads.boundary_payload import load_boundary,validate_ckks_domain
    from full_boundary_runner import FullPair
    out = Path(out).resolve()
    if out.exists() and not resume:
        raise FileExistsError(f"Use a new output directory or --resume: {out}")
    out.mkdir(parents=True, exist_ok=True)
    try:
        if path is None:
            raise ValueError("--load-file is required for real_yolo_boundary")
        payload = load_boundary(path)
        domain=validate_ckks_domain(payload,38)
        atomic_json(out/'domain_preflight.json',domain)
        sources = experiment_sources()
        manifest = {
            'load_mode': 'real_yolo_boundary', 'workload': payload['path'],
            'workload_sha256': payload['sha256'],
            'source_hashes': {source_name(p): fingerprint(p) for p in sources},
            'batch': len(payload['x_int']), 'terms': payload['x_int'].shape[1],
            'rtts_ms': [0, 80], 'repetitions_per_condition': 1, 'warmups': 0,
            'optimization': 'native', 'purpose': 'acceptance run, not statistical benchmark',
            'scope': 'Selected Conv+BN outputs with separate ReLU; original YOLO SiLU unchanged.',
            'online_interval': 'C encrypted upload start to S serialized return in memory; disk IO excluded',
            'wire_bytes': 'actual frames counted once incl 4-byte framing, authentication fields, nonce and tag; excludes TCP/IP',
            'conversion': {'N': 8192, 'modulus_bits': [40,40,40], 'scale': 2**38,
                           'k': 32, 'f': 12, 'p': 40, 'shift': 66},
            'packing': 'K ciphertexts of d slots; plaintext multiplication, sum, single rescale, bias',
            'real_affine_scales': {'input':2**44,'weight':'q_drop / 64','output':2**38},
        }
        manifest_path = out/'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
                raise ValueError("Resume rejected: source, data or configuration changed")
        else:
            atomic_json(manifest_path, manifest)
        for rtt in (0, 80):
            trial_path = out/f'trial_rtt{rtt}.json'
            if trial_path.exists():
                continue
            atomic_json(out/'state.json', {'status':'RUNNING', 'active_rtt_ms':rtt, 'timestamp':now()})
            pair = None
            try:
                pair = FullPair('native')
                affinity = pin_pair(pair)
                row, trace = pair.run_full(len(payload['x_int']), rtt, 0, workload=payload)
                write_csv(out/f'trace_rtt{rtt}.csv', trace)
                row['affinity'] = affinity
                checks = ['conversion_errors','relu_errors','sign_errors','carry_errors','ckks_return_grid_errors']
                row['accepted'] = not any(row[k] for k in checks) and not any(row['integer_reference_errors'].values())
            except Exception:
                row = {'target_rtt_ms':rtt, 'accepted':False, 'failures':1,
                       'failure_reason':traceback.format_exc()}
            finally:
                if pair:pair.close()
            atomic_json(trial_path, row)
            display = {k:v for k,v in row.items() if k not in ('integer_reference_failures','good_event')}
            if 'good_event' in row:display['good_event_conditions']=row['good_event']['conditions']
            display['first_failures'] = row.get('integer_reference_failures', [])[:8]
            display['complete_diagnostics'] = str(trial_path)
            print(json.dumps(display, ensure_ascii=False), flush=True)
        rows = [json.loads((out/f'trial_rtt{rtt}.json').read_text(encoding='utf-8')) for rtt in (0,80)]
        accepted = all(r['accepted'] for r in rows)
        atomic_json(out/'summary.json', {'accepted':accepted, 'trials':rows})
        atomic_json(out/'state.json', {'status':'ACCEPTED' if accepted else 'ACCEPTANCE_FAILED',
                    'timestamp':now(), 'resume_command':f'--load-mode real_yolo_boundary --load-file "{path}" --output "{out}" --resume',
                    'next_step':'Review integer_reference_failures; do not change cryptographic parameters silently.'})
        if not accepted:
            raise RuntimeError(f"Real-boundary acceptance failed; concrete values saved in {out}")
        return rows
    except Exception:
        atomic_json(out/'failure.json', {'timestamp':now(), 'failure':traceback.format_exc()})
        raise
