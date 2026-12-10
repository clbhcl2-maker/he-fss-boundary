from common import OUTPUT
"""指定去遮罩恢复方法的机制演示；没有密码学安全证明或经验恢复率猜测。"""
import multiprocessing as mp
import pickle
import subprocess
import sys
import secrets
import struct
import numpy as np
from common import CONFIG,ROOT,write_csv,write_json,now
from session_runner import EndpointPair
from secure_channel import HEADER,parse_tlvs,CLEAR

def observer_send(process,value):
    data=pickle.dumps(value,protocol=5)
    process.stdin.write(struct.pack('!I',len(data))+data)
    process.stdin.flush()

def observer_receive(process):
    def exact(n):
        output=b''
        while len(output)<n:
            chunk=process.stdout.read(n-len(output))
            if not chunk:
                raise EOFError('观察者退出')
            output+=chunk
        return output
    size,=struct.unpack('!I',exact(4))
    return pickle.loads(exact(size))

def masked_payloads(values):
    n=len(values)
    zc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
    zs=(values-zc).astype(np.uint32)
    rc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
    rs=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
    return [(zc+rc).astype(np.uint32).tobytes(),(zs+rs).astype(np.uint32).tobytes()],(rc+rs).astype(np.uint32).tobytes()

def run_listening(outdir=None):
    out=OUTPUT/'raw/C1' if outdir is None else outdir
    # 使用独立入口，避免 multiprocessing 的主模块初始化将控制器配置带入 D。
    observer=subprocess.Popen([sys.executable,str(ROOT/'src/observer_standalone.py')],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    pair=EndpointPair()
    rows=[]
    try:
        for i in range(CONFIG['warmups']+CONFIG['repetitions']):
            seed=CONFIG['synthetic_seed']+i
            values=np.random.default_rng(seed).integers(0,1<<32,CONFIG['primary_batch'],dtype=np.uint32)
            for clear_only in (True,False):
                name='自建无保密交换基线' if clear_only else '真实通道保护交换'
                payloads,r=masked_payloads(values)
                next_payloads,r_next=masked_payloads(values)
                try:
                    row,trace,frames=pair.run('A2',0,public=b'',reply=b'',payloads=payloads,
                                             clear_only=clear_only,second_payloads=next_payloads)
                    observer_send(observer,{'listening_frames':frames,'dealer_masks':[r,r_next]})
                    recovery=observer_receive(observer)
                    for epoch in (0,1):
                        candidate=recovery.pop(f'candidate_{epoch}')
                        if candidate is None:
                            row[f'recovery_checked_{epoch}']='NA'
                            row[f'recovery_errors_{epoch}']='NA'
                        else:
                            candidate=np.frombuffer(candidate,dtype='<u4')
                            row[f'recovery_checked_{epoch}']=len(values)
                            row[f'recovery_errors_{epoch}']=int(np.count_nonzero(candidate!=values))
                    row.update(recovery)
                    row.update({'condition':name,'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],
                                'synthetic_seed':seed,'batch':len(values)})
                    write_csv(out/f'trace_{"clear" if clear_only else "protected"}_trial{i:02d}.csv',trace)
                    path=out/f'listening_{"clear" if clear_only else "protected"}_trial{i:02d}.bin'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(b''.join(struct.pack('!I',len(f))+f for f in frames))
                except Exception as e:
                    row={'condition':name,'trial':i-CONFIG['warmups'],'warmup':i<CONFIG['warmups'],
                         'failures':1,'failure_reason':str(e),'timestamp':now()}
                    pair.close();pair=EndpointPair()
                rows.append(row);write_csv(out/'trials.csv',rows)
            print(f'监听机制演示：试验{i+1}/{CONFIG["warmups"]+CONFIG["repetitions"]}',flush=True)
    finally:
        pair.close()
        observer_send(observer,None)
        try:
            observer.wait(timeout=2)
        except subprocess.TimeoutExpired:
            observer.kill();observer.wait(timeout=2)
        for stream in (observer.stdin,observer.stdout,observer.stderr):
            stream.close()
    return rows

if __name__=='__main__':
    run_listening()
