"""分阶段安全转换的公开参数、真实随机 OT 适配及独立精确整数参考。"""
import ctypes,hashlib,hmac,json,secrets,time
import numpy as np
from common import ROOT,write_json,fingerprint
N=8192;P=40;SHIFT=P+30-12

def cosine_table():
    path=ROOT/'configs/finite_cosine_p40.npy'
    if not path.exists():
        import mpmath as mp
        mp.mp.dps=90
        data=[]
        for t in range(2*N):
            v=mp.cos(mp.pi*t/N)*(1<<P)
            data.append(int(mp.floor(v+mp.mpf('.5'))) if v>=0 else -int(mp.floor(-v+mp.mpf('.5'))))
        np.save(path,np.array(data,dtype=np.int64))
    return np.load(path)

def uniform_prime(size,q):
    # q 是 40 位奇素数：安全随机比特截取后拒绝越界样本，无取模偏差。
    values=np.frombuffer(secrets.token_bytes(size*8),dtype='<u8').copy()&((1<<40)-1)
    for i in np.flatnonzero(values>=q):values[i]=secrets.randbelow(q)
    return values

def pad64(key,sid,index,branch,q):
    domain=b'ShiYan-private-CKKS-product64-v1|'+sid+q.to_bytes(8,'little')+index.to_bytes(4,'little')+bytes([branch])
    return int.from_bytes(hmac.new(key,domain,hashlib.sha256).digest()[:8],'little')

def product_send(sk,q,pairs,corrections,sid,native=None):
    count=len(sk)*40;r=uniform_prime(count,q).reshape(len(sk),40)
    messages=np.empty((len(sk),40,2),dtype=np.uint64)
    messages[:,:,0]=(q-r)%q
    weighted=sk.copy()
    for b in range(40):
        messages[:,b,1]=(messages[:,b,0]+weighted)%q
        weighted=(weighted*2)%q
    data=messages.reshape(count,2).copy()
    if native is not None:native.mask(data,pairs,corrections,sid,q)
    else:
        for i in range(count):
            d=int(corrections[i])
            for branch in (0,1):
                key_branch=branch^d
                key=pairs[i*32+key_branch*16:i*32+(key_branch+1)*16]
                data[i,branch]^=np.uint64(pad64(key,sid,i,branch,q))
    return (r.sum(axis=1)%q).astype(np.uint64),data.tobytes()

def product_receive(data,selected,bits,sid,q,native=None):
    messages=np.frombuffer(data,dtype='<u8').reshape(len(bits),2)
    if native is not None:result=native.unmask(messages,selected,bits,sid,q)
    else:
        result=np.empty(len(bits),dtype=np.uint64)
        for i,b in enumerate(bits):
            branch=int(b);key=selected[i*16:(i+1)*16]
            result[i]=messages[i,branch]^np.uint64(pad64(key,sid,i,branch,q))
    if np.any(result>=q):raise ValueError('秘密乘积 OT 输出不在规定素数域')
    return (result.reshape(-1,40).sum(axis=1)%q).astype(np.uint64)

def finite_reference(c0,c1,sk,q,cosine,slots,shift=SHIFT,observe=False):
    """与原生环份额解码不同的实现：20 位拆分，四次精确 int64 点积。"""
    import tenseal.sealapi.util as util
    from tenseal import sealapi
    values=[(int(a)+int(b)*int(s))%q for a,b,s in zip(c0,c1,sk)]
    coefficients=np.array(util.inverse_ntt_negacyclic_harvey(values,util.NTTTables(13,sealapi.Modulus(q))),dtype=np.int64)
    coefficients%=q
    coefficients=np.where(coefficients>(q-1)//2,coefficients-q,coefficients)
    low=coefficients&((1<<20)-1);high=coefficients>>20
    powers=np.array([pow(3,j,2*N) for j in range(slots)],dtype=np.int64)
    reference=[];unrounded=[]
    for start in range(0,slots,64):
        phases=(powers[start:start+64,None]*np.arange(N)[None,:])&(2*N-1)
        a=cosine[phases];al=a&((1<<20)-1);ah=a>>20
        d00=al@low;d01=al@high;d10=ah@low;d11=ah@high
        for a0,a1,a2,a3 in zip(d00,d01,d10,d11):
            u=int(a0)+((int(a1)+int(a2))<<20)+(int(a3)<<40)
            if observe:unrounded.append(u)
            rounded=(abs(u)+(1<<(shift-1)))>>shift
            if u<0:rounded=-rounded
            reference.append(rounded&((1<<32)-1))
    result=np.array(reference,dtype=np.uint32)
    return (result,unrounded) if observe else result
