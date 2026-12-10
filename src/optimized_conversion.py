from common import NATIVE_DIR, TOOLS
"""保留128位有限接口：比较位的真实ROT算术重分享及等字节原生适配。"""
import ctypes,hashlib,hmac,os,secrets
import numpy as np
from common import ROOT
R128=(1<<128)-1

def bind_variant_spec(variant):
    import secure_channel
    base=hashlib.sha256(b'ShiYan-v1|k32|f12|ML-KEM-768|HKDF-SHA256|AES-256-GCM|Ed25519|independent-direction-kem').digest()
    secure_channel.SPEC=base if variant=='baseline' else hashlib.sha256(base+b'|finite-gc-optimization-20261013|'+variant.encode('ascii')).digest()

class NativeProductPads:
    def __init__(self):
        self.directories=[]
        for path in [TOOLS/'openmp/Library/bin',NATIVE_DIR,TOOLS/'openssl/Library/bin']:
            if os.path.isdir(path):self.directories.append(os.add_dll_directory(str(path)))
        self.lib=ctypes.CDLL(str(NATIVE_DIR/'shiyan_sci.dll'))
        self.lib.sci_last_error.restype=ctypes.c_char_p
        self.lib.sci_product_mask64.argtypes=[ctypes.c_size_t,ctypes.c_uint64,*[ctypes.c_void_p]*4]
        self.lib.sci_product_unmask64.argtypes=[ctypes.c_size_t,ctypes.c_uint64,*[ctypes.c_void_p]*5]
    def check(self,result):
        if result:raise RuntimeError(self.lib.sci_last_error().decode('utf-8','replace'))
    def mask(self,data,pairs,corrections,sid,q):
        data=np.asarray(data,dtype=np.uint64);corrections=np.ascontiguousarray(corrections,dtype=np.uint8)
        if not data.flags.c_contiguous or len(pairs)!=data.shape[0]*32 or len(corrections)!=data.shape[0] or len(sid)!=16:
            raise ValueError('原生秘密乘积输入长度错误')
        pk=ctypes.create_string_buffer(pairs);session=ctypes.create_string_buffer(sid)
        self.check(self.lib.sci_product_mask64(len(data),q,session,pk,corrections.ctypes.data,data.ctypes.data))
    def unmask(self,data,selected,bits,sid,q):
        data=np.ascontiguousarray(data,dtype=np.uint64);bits=np.ascontiguousarray(bits,dtype=np.uint8)
        if len(selected)!=len(bits)*16 or data.shape!=(len(bits),2) or len(sid)!=16:raise ValueError('原生OT接收长度错误')
        pk=ctypes.create_string_buffer(selected);session=ctypes.create_string_buffer(sid);out=np.empty(len(bits),dtype=np.uint64)
        self.check(self.lib.sci_product_unmask64(len(bits),q,session,pk,bits.ctypes.data,data.ctypes.data,out.ctypes.data))
        return out

def centre_pad(key,sid,q,index,branch):
    domain=b'ShiYan-centre-B2A128-v1|'+sid+q.to_bytes(8,'little')+index.to_bytes(4,'little')+bytes([branch])
    return int.from_bytes(hmac.new(key,domain,hashlib.sha256).digest()[:16],'little')

def centre_send(field,flags,q,pairs,corrections,sid):
    """发送方 C：a_C=x_C-r_0-r_1；OT消息为 q*b_C-r 或 q*(1-b_C)-r。"""
    field=np.asarray(field,dtype=np.uint64);flags=np.asarray(flags,dtype=np.uint8)
    if len(flags)!=len(field)*2 or len(pairs)!=len(flags)*32 or len(corrections)!=len(flags):raise ValueError('中心化ROT材料长度错误')
    pads=secrets.token_bytes(len(flags)*16);messages=bytearray(len(flags)*32);out=bytearray(len(field)*16)
    for i in range(len(flags)):
        r=int.from_bytes(pads[i*16:(i+1)*16],'little');bit=int(flags[i]);d=int(corrections[i])
        for branch in (0,1):
            message=(q*(bit if branch==0 else 1-bit)-r)&R128
            key_branch=branch^d
            key=pairs[i*32+key_branch*16:i*32+(key_branch+1)*16]
            encrypted=message^centre_pad(key,sid,q,i,branch)
            messages[i*32+branch*16:i*32+(branch+1)*16]=encrypted.to_bytes(16,'little')
    for j,v in enumerate(field):
        r0=int.from_bytes(pads[j*32:j*32+16],'little');r1=int.from_bytes(pads[j*32+16:j*32+32],'little')
        out[j*16:(j+1)*16]=((int(v)-r0-r1)&R128).to_bytes(16,'little')
    return bytes(out),bytes(messages)

def centre_receive(field,flags,q,selected,sid,data):
    """接收方 S 使用真实 ROT 的选择密钥，仅解开所选分支。"""
    field=np.asarray(field,dtype=np.uint64);flags=np.asarray(flags,dtype=np.uint8)
    if len(flags)!=len(field)*2 or len(selected)!=len(flags)*16 or len(data)!=len(flags)*32:raise ValueError('中心化消息OT长度错误')
    correction_shares=[]
    for i,b in enumerate(flags):
        branch=int(b);cipher=int.from_bytes(data[i*32+branch*16:i*32+(branch+1)*16],'little')
        key=selected[i*16:(i+1)*16]
        correction_shares.append(cipher^centre_pad(key,sid,q,i,branch))
    return b''.join(((int(v)-correction_shares[2*j]-correction_shares[2*j+1])&R128).to_bytes(16,'little') for j,v in enumerate(field))

def rounding_quotient_reference(value,shift):
    quotient,remainder=divmod(value,1<<shift);half=1<<(shift-1)
    return quotient+int(remainder>=half and (value>=0 or remainder!=half))
