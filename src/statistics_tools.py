"""Statistics from newly generated records; no manuscript or historical results."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
from common import CONFIG,write_csv,write_json
from compare_real_boundary import accepted

ERRORS=('errors','sign_errors','rot_errors','conversion_errors','relu_errors','carry_errors','ckks_return_grid_errors','ideal_rational_fraction_errors','established_errors')
def correct(row):
    if int(row.get('failures') or 0):return False
    if any(int(row.get(k) or 0) for k in ERRORS):return False
    return all(v in (None,0) for v in row.get('integer_reference_errors',{}).values())

def summarize(directory,functional=False,plot=False):
    directory=Path(directory);groups=defaultdict(list)
    for path in directory.rglob('trials.csv'):
        with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        for row in rows:
            group=(str(path.parent.relative_to(directory)),row.get('mode',row.get('condition',row.get('optimization_variant',''))),row.get('batch',''),row.get('target_rtt_ms','0'))
            groups[group].append(row)
    trialdir=directory/'trials'
    if trialdir.is_dir():
        rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(trialdir.glob('*.json'))]
        for row in rows:groups[('real',row['activation'],str(row.get('batch','')),str(row['target_rtt_ms']))].append(row)
    if not groups:raise ValueError('No experiment records')
    result=[]
    for group,rows in groups.items():
        if not all(correct(row) for row in rows):raise ValueError('Failed record retained: '+str(group))
        warm=lambda r:r.get('warmup') in (True,'True')
        samples=[row for row in rows if not warm(row)]
        if not functional and (len(samples)!=CONFIG['repetitions'] or sum(warm(row) for row in rows)!=CONFIG['warmups']):raise ValueError('Incomplete formal group: '+str(group))
        metrics=sorted({k for row in samples for k in row if k.endswith(('_ms','_bytes','_gates'))})
        for key in metrics:
            values=[float(row[key]) for row in samples if row.get(key) not in ('',None)]
            if not values:continue
            result.append(dict(experiment=group[0],variant=group[1],batch=group[2],rtt_ms=group[3],metric=key,n=len(values),mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None,category='functional check only' if functional else 'new repeated measurement'))
    write_json(directory/'statistics_summary.json',result);write_csv(directory/'statistics_summary.csv',result)
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for metric in ('online_ms','online_bytes'):
            rows=[x for x in result if x['metric']==metric]
            if not rows:continue
            fig,ax=plt.subplots(figsize=(max(6,len(rows)*.75),4))
            ax.bar(range(len(rows)),[x['mean'] for x in rows],yerr=[x['sample_sd'] or 0 for x in rows],capsize=3)
            ax.set_xticks(range(len(rows)),[f"{x['experiment']}/{x['variant']}\nn={x['batch']},RTT={x['rtt_ms']}" for x in rows],rotation=45,ha='right')
            ax.set_ylabel(metric);ax.set_title('Functional observations (not performance statistics)' if functional else 'New measurements: mean +/- sample SD');fig.tight_layout();fig.savefig(directory/(metric+'.png'),dpi=160);plt.close(fig)
    return result
