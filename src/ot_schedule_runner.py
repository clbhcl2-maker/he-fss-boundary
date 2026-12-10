from common import OUTPUT
from pathlib import Path
from common import CONFIG,ROOT,write_csv,now
from session_runner import EndpointPair

def run_ot_schedule(outdir=None,smoke=False):
    out=Path(outdir or OUTPUT/'raw/A_OT')
    pair=EndpointPair()
    rows=[]
    try:
        for rtt in ([0] if smoke else CONFIG['rtt_ms']):
            for i in range(1 if smoke else CONFIG['warmups']+CONFIG['repetitions']):
                for mode in (('A2','A3') if i%2==0 else ('A3','A2')):
                    try:
                        row,trace,_=pair.run(mode,rtt,with_ot=True,batch=64 if smoke else CONFIG['primary_batch'])
                        row['mode']='A2_OT独立' if mode=='A2' else 'A3_OT捎带'
                        row.update({'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups']})
                        write_csv(out/f'trace_{mode}_rtt{rtt}_trial{i:02d}.csv',trace)
                    except Exception as e:
                        row={'mode':mode,'target_rtt_ms':rtt,'trial':i-CONFIG['warmups'],
                             'warmup':i<CONFIG['warmups'],'failures':1,'failure_reason':str(e),'timestamp':now()}
                        pair.close();pair=EndpointPair()
                    rows.append(row);write_csv(out/'trials.csv',rows)
                print(f'OT 初始化捎带：RTT目标{rtt}毫秒，试验{i+1}',flush=True)
    finally:
        pair.close()
    return rows

if __name__=='__main__':
    import sys
    run_ot_schedule(OUTPUT/'raw/A_OT_smoke' if '--smoke' in sys.argv else None,smoke='--smoke' in sys.argv)
