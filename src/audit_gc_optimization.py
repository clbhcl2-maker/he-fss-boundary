from common import OUTPUT, NATIVE_DIR
"""审计完整复测、实际发送计账与断点续测源版本，结果不含秘密状态。"""
import argparse,csv,json,hashlib
from pathlib import Path
from collections import Counter
from common import ROOT,write_json,fingerprint,now

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def audit(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    source_checks={s:fingerprint(out/'source_snapshot'/s if (out/'source_snapshot'/s).exists() else ROOT/s)==h for s,h in manifest['source_hashes'].items()}
    current_checks={s:fingerprint(NATIVE_DIR/Path(s).name if s.startswith('native/') else ROOT/s)==h for s,h in manifest['source_hashes'].items()}
    if not all(source_checks.values()):raise ValueError('测量源码或后端与清单不一致；请先核对变更')
    earlier=out/'manifest_before_resume_20261014.json'
    resume_same=not earlier.exists() or json.loads(earlier.read_text(encoding='utf-8'))['source_hashes']==manifest['source_hashes']
    assert resume_same,'中断前后源版本不同'
    results={};trace_hashes={};sessions=set();delay_means={}
    for target,variants in [('full_boundary',('baseline','circuit','native')),('carry_return',('baseline','optimized'))]:
        rows=read(out/target/'trials.csv');counts=Counter();trace_count=0
        for r in rows:
            assert int(r['batch'])==4096 and r['smoke_only']=='False'
            assert r['resident_endpoint_pairs']=='1' and r['C_logical_cpu']!=r['S_logical_cpu']
            assert int(r['failures'])==0
            assert all(int(r.get(k,0))==0 for k in ['conversion_errors','relu_errors','sign_errors','carry_errors','ckks_return_grid_errors'])
            variant=r['optimization_variant'];rtt=int(r['target_rtt_ms']);i=int(r['run_index'])
            assert variant in variants and rtt in (0,80) and i in range(25)
            assert r['warmup']==str(i<5) and int(r['synthetic_seed'])==20261011+i
            counts[variant,rtt,r['warmup']]+=1
            path=out/target/f'trace_{variant}_n4096_rtt{rtt}_trial{i:02d}.csv'
            trace=read(path);trace_count+=1;trace_hashes[str(path.relative_to(out))]=fingerprint(path)
            assert all(t['operation']=='send' for t in trace),'计账应只有发送事件'
            sid={t['sid'] for t in trace};assert len(sid)==1
            session=next(iter(sid));assert session not in sessions,'重复会话标识';sessions.add(session)
            identities={(t['role'],t['sequence']) for t in trace};assert len(identities)==len(trace),'会话方向内记录序号重复'
            assert all(t['protected']=='True' for t in trace if t['phase']=='在线')
            if target=='full_boundary':
                online=[t for t in trace if t['phase']=='在线' and t['protocol_stage']!='建链与消息调度']
                prep=[t for t in trace if t['phase']=='初始化']
                assert sum(int(t['length']) for t in prep)==int(r['preprocessing_network_bytes'])
                assert r['internal_ring_bits']=='128' and r['return_context_threads']=='1'
            else:
                online=[t for t in trace if int(t['kind']) in (13,14)]
                prep=[t for t in trace if int(t['kind'])==9]
                assert sum(int(t['length']) for t in prep)==int(r['preprocessing_bytes'])
            assert sum(int(t['length']) for t in online)==int(r['online_bytes'])
            online_ids={t['event'] for t in online};prep_ids={t['event'] for t in prep}
            link=[t for t in trace if t['event'] not in online_ids|prep_ids]
            assert sum(int(t['length']) for t in link)==int(r['channel_setup_bytes'])
            for direction in ('C','S'):
                sent=[t for t in trace if t['role']==direction]
                forwarded=[int(t['proxy_forwarded_ns']) for t in sent]
                assert forwarded==sorted(forwarded),'转发顺序不一致'
            waits=[(int(t['proxy_forwarded_ns'])-int(t['proxy_received_ns']))/1e6 for t in trace]
            if rtt==80:assert min(waits)>=39.0,'人工延迟未作用于发送路径'
            delay_means.setdefault((target,rtt),[]).extend(waits)
        for v in variants:
            for rtt in (0,80):assert counts[v,rtt,'True']==5 and counts[v,rtt,'False']==20
        assert trace_count==25*2*len(variants)
        results[target]={'总记录':len(rows),'正式测量':sum(r['warmup']=='False' for r in rows),'预热':sum(r['warmup']=='True' for r in rows),'trace文件':trace_count,'错误及失败':0}
    summary={'审计时间':now(),'原始目录':str(out),'结论':'完整记录、独立会话、受保护在线发送、顺序转发和实际通信逐条核对通过',
             '断点前后源码一致':resume_same,'测量归档源码哈希核对':source_checks,'当前源码与测量版本一致':current_checks,'实验记录':results,
             '唯一会话数量':len(sessions),'每帧代理等待毫秒':[{'实验':k[0],'目标往返毫秒':k[1],'最小值':min(v),'均值':sum(v)/len(v),'最大值':max(v)} for k,v in delay_means.items()],
             'trace_sha256':trace_hashes,'原始CSV_sha256':{t:fingerprint(out/t/'trials.csv') for t in results},
             '限制':'序号与会话审计支持nonce管理的工程核验，不替代密码安全证明；代理等待包括转发操作和调度，不能作为协议纯计算时间。'}
    write_json(out/'trace_audit.json',summary)
    print('受控200次正式测量、50次预热及250份消息记录审计通过。')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT/'raw/gc_optimization_controlled_20261013');a=p.parse_args();audit(a.output)
