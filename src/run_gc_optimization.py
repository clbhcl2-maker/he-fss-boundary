"""真实复测原版与优化消融，逐试验落盘并更新批次 progress.json。"""
import argparse,csv,json,os,re,time,traceback
from pathlib import Path
from common import ROOT,CONFIG,write_json,write_csv,fingerprint,now,pin_pair
from full_boundary_runner import FullPair
from carry_return_runner import CarryReturnPair
from transport import calibrate
VARIANTS=('baseline','circuit','native')

def progress(stage,message,out):
    write_json(out/'progress.json',{'stage':stage,'message':message,'output':str(out)})

def rows_from(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def atomic_csv(path,rows):
    tmp=path.with_suffix('.tmp');write_csv(tmp,rows);os.replace(tmp,path)

def correct(row):
    return not int(row.get('failures',0)) and not any(int(row.get(k,0)) for k in ['conversion_errors','relu_errors','sign_errors','carry_errors','ckks_return_grid_errors'])

def run_full_variants(out,smoke=False):
    root=out/'full_boundary';root.mkdir(parents=True,exist_ok=True)
    path=root/'trials.csv';rows=rows_from(path)
    if any(not correct(row) for row in rows):raise RuntimeError('Existing failed trial retained; inspect diagnostics and use a separately named batch')
    done={(r['optimization_variant'],int(r['target_rtt_ms']),int(r['run_index'])) for r in rows}
    pair=None
    try:
        if not smoke and not(root/'calibration.csv').exists():write_csv(root/'calibration.csv',[r for t in (0,80) for r in calibrate(t)])
        for rtt in ([0] if smoke else [0,80]):
            for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                order=VARIANTS[i%3:]+VARIANTS[:i%3]
                for variant in order:
                    if (variant,rtt,i) in done:continue
                    n=64 if smoke else CONFIG['primary_batch'];row=None
                    try:
                        pair=FullPair(variant);affinity=pin_pair(pair)
                        row,trace=pair.run_full(n,rtt,CONFIG['synthetic_seed']+i)
                        row.update({'C_logical_cpu':affinity['C'],'S_logical_cpu':affinity['S'],'return_context_threads':1,'resident_endpoint_pairs':1})
                        write_csv(root/f'trace_{variant}_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception:
                        row={'batch':n,'target_rtt_ms':rtt,'optimization_variant':variant,'failures':1,'failure_reason':traceback.format_exc(),'timestamp':now()}
                    finally:
                        if pair:pair.close();pair=None
                    row.update({'run_index':i,'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'] and not smoke,
                                'synthetic_seed':CONFIG['synthetic_seed']+i,'smoke_only':smoke})
                    rows.append(row);atomic_csv(path,rows)
                    print(f'{variant}：n={n}，目标往返={rtt}ms，试验={i+1}，在线={row.get("online_ms")}ms，通信={row.get("online_bytes")}B，失败={row["failures"]}',flush=True)
                    progress('阶段 4 连续试跑' if smoke else '阶段 5 连续有限边界复测',f'已保存 {len(rows)} 条记录；刚完成 {variant} / {rtt} ms / 第 {i+1} 次。'+('正确性通过。' if correct(row) else '验收失败，停止此批次并保留诊断。'),out)
                    if not correct(row):raise RuntimeError('真实有限边界验收失败，不能生成成功结论')
    finally:
        if pair:pair.close()
    return rows

def run_carry_variants(out,smoke=False):
    root=out/'carry_return';root.mkdir(parents=True,exist_ok=True)
    path=root/'trials.csv';rows=rows_from(path)
    if any(not correct(row) for row in rows):raise RuntimeError('Existing failed trial retained; inspect diagnostics and use a separately named batch')
    done={(r['optimization_variant'],int(r['target_rtt_ms']),int(r['run_index'])) for r in rows}
    pair=None
    try:
        if not smoke and not(root/'calibration.csv').exists():write_csv(root/'calibration.csv',[r for t in (0,80) for r in calibrate(t)])
        for rtt in ([0] if smoke else [0,80]):
            for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                for variant in (('baseline','optimized') if i%2==0 else ('optimized','baseline')):
                    if (variant,rtt,i) in done:continue
                    n=64 if smoke else CONFIG['primary_batch']
                    try:
                        pair=CarryReturnPair(variant=='optimized');affinity=pin_pair(pair)
                        row,trace=pair.run_carry(n,rtt,CONFIG['synthetic_seed']+i)
                        row.update({'C_logical_cpu':affinity['C'],'S_logical_cpu':affinity['S'],'resident_endpoint_pairs':1})
                        write_csv(root/f'trace_{variant}_n{n}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception:row={'batch':n,'target_rtt_ms':rtt,'optimization_variant':variant,'failures':1,'failure_reason':traceback.format_exc(),'timestamp':now()}
                    finally:
                        if pair:pair.close();pair=None
                    row.update({'run_index':i,'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'] and not smoke,'synthetic_seed':CONFIG['synthetic_seed']+i,'smoke_only':smoke})
                    rows.append(row);atomic_csv(path,rows)
                    print(f'进位 {variant}：n={n}，目标往返={rtt}ms，试验={i+1}，在线={row.get("online_ms")}ms，失败={row["failures"]}',flush=True)
                    progress('阶段 4 进位连续试跑' if smoke else '阶段 5 进位回流复测',f'已保存 {len(rows)} 条记录；刚完成 {variant} / {rtt} ms / 第 {i+1} 次。',out)
                    if not correct(row):raise RuntimeError('进位回流验收失败')
    finally:
        if pair:pair.close()
    return rows
