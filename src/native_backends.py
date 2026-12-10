from common import NATIVE_DIR
"""成熟后端的薄适配；秘密材料仅在端点/预处理进程内存及受控 IPC 中。"""
import ctypes as ct
import hashlib
import hmac
import secrets
import struct
import time
import numpy as np
from common import ROOT
from integer_reference import H

P=ct.c_void_p

class DCF:
    def __init__(self):
        self.lib=ct.CDLL(str(NATIVE_DIR/'shiyan_dcf.dll'))
        self.lib.dcf_key_bytes.restype=ct.c_size_t
        self.key_bytes=self.lib.dcf_key_bytes()
        self.lib.dcf_generate.argtypes=[ct.c_size_t,P,P,P,P,P]
        self.lib.dcf_evaluate.argtypes=[ct.c_size_t,ct.c_uint8,P,P,P,P,P]

    def generate(self,masks):
        masks=np.ascontiguousarray(masks,dtype=np.uint32)
        n=len(masks)
        prg=secrets.token_bytes(64)
        roots=secrets.token_bytes(n*64)
        outc=ct.create_string_buffer(n*2*self.key_bytes)
        outs=ct.create_string_buffer(n*2*self.key_bytes)
        result=self.lib.dcf_generate(n,masks.ctypes.data,prg,roots,outc,outs)
        if result:
            raise RuntimeError('DCF 密钥生成失败')
        return prg,outc.raw,outs.raw

    def evaluate(self,party,keys,prg,n_values,delta):
        values=np.ascontiguousarray(n_values,dtype=np.uint32)
        delta=np.ascontiguousarray(delta,dtype=np.uint8)
        output=np.empty(len(values),dtype=np.uint8)
        result=self.lib.dcf_evaluate(len(values),party,keys,prg,values.ctypes.data,delta.ctypes.data,output.ctypes.data)
        if result:
            raise RuntimeError('DCF 密钥求值失败')
        return output

class ROT:
    def __init__(self,role,n):
        self.role,self.n=role,n
        self.lib=ct.CDLL(str(NATIVE_DIR/'shiyan_rot.dll'))
        self.lib.rot_new.argtypes=[ct.c_int,ct.c_size_t];self.lib.rot_new.restype=P
        self.lib.rot_ready.argtypes=[P];self.lib.rot_ready.restype=ct.c_int
        self.lib.rot_outbound_size.argtypes=[P];self.lib.rot_outbound_size.restype=ct.c_size_t
        self.lib.rot_pop.argtypes=[P,P,ct.c_size_t]
        self.lib.rot_feed.argtypes=[P,P,ct.c_size_t]
        self.lib.rot_materials.argtypes=[P,P,P,P]
        self.lib.rot_error.argtypes=[P];self.lib.rot_error.restype=ct.c_char_p
        self.lib.rot_delete.argtypes=[P]
        self.handle=self.lib.rot_new(role,n)
        if not self.handle:
            raise RuntimeError('真实 ROT 后端初始化失败')

    def _check(self,result):
        if result<0:
            raise RuntimeError(self.lib.rot_error(self.handle).decode('utf-8',errors='replace'))
        return result

    def ready(self):
        return bool(self._check(self.lib.rot_ready(self.handle)))

    def outbound(self):
        n=self.lib.rot_outbound_size(self.handle)
        if not n:
            return b''
        buff=ct.create_string_buffer(n)
        self._check(self.lib.rot_pop(self.handle,buff,n))
        return buff.raw

    def feed(self,data):
        self._check(self.lib.rot_feed(self.handle,data,len(data)))

    def materials(self):
        pairs=ct.create_string_buffer(self.n*32)
        choices=ct.create_string_buffer(self.n)
        selected=ct.create_string_buffer(self.n*16)
        self._check(self.lib.rot_materials(self.handle,pairs,choices,selected))
        return pairs.raw,np.frombuffer(choices.raw,dtype=np.uint8).copy(),selected.raw

    def close(self):
        if self.handle:
            self.lib.rot_delete(self.handle);self.handle=None

def pad(key,sid,direction,index,j):
    context=b'ShiYan-ROT-pad-v1|'+sid+struct.pack('!BI BH',direction,index,j,32)
    return int.from_bytes(hmac.new(key,context,hashlib.sha256).digest()[:4],'little')

def encode_ot(messages,pairs,corrections,sid,direction):
    # 下标只重排已由真实 ROT 安全生成的发送方两把密钥；不代替 OT。
    output=np.empty((len(messages),2),dtype='<u4')
    for i,(m0,m1) in enumerate(messages):
        for j,m in enumerate((m0,m1)):
            keyindex=j^int(corrections[i])
            key=pairs[i*32+keyindex*16:i*32+(keyindex+1)*16]
            output[i,j]=int(m)^pad(key,sid,direction,i,j)
    return output.tobytes()

def decode_ot(cipher,selected,choices,sid,direction):
    data=np.frombuffer(cipher,dtype='<u4').reshape(-1,2)
    result=np.empty(len(choices),dtype=np.uint32)
    for i,q in enumerate(choices):
        key=selected[i*16:(i+1)*16]
        result[i]=int(data[i,int(q)])^pad(key,sid,direction,i,int(q))
    return result

def prepare_dcf(n,backend):
    start=time.perf_counter_ns()
    rc=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
    rs=np.frombuffer(secrets.token_bytes(n*4),dtype='<u4').copy()
    masks=(rc+rs).astype(np.uint32)
    dc=np.frombuffer(secrets.token_bytes(n),dtype=np.uint8).copy()&1
    ds=dc^(masks>=H).astype(np.uint8)
    prg,kc,ks=backend.generate(masks)
    end=time.perf_counter_ns()
    c={'mask':rc,'delta':dc,'prg':prg,'keys':kc}
    s={'mask':rs,'delta':ds,'prg':prg,'keys':ks}
    serialized=2*(n*4+n+64+n*2*backend.key_bytes)
    return [c,s],{'dealer_start_ns':start,'dealer_end_ns':end,
                 'dcf_generation_ms':(end-start)/1e6,'dcf_material_bytes':serialized}

def validate_native():
    dcf=DCF()
    n=256
    materials,_=prepare_dcf(n,dcf)
    r=materials[0]['mask']+materials[1]['mask']
    base=np.random.default_rng(20261011).integers(0,1<<32,n,dtype=np.uint32)
    base[:6]=[0,1,H-1,H,H+1,(1<<32)-1]
    point=base+r
    bc=dcf.evaluate(0,materials[0]['keys'],materials[0]['prg'],point,materials[0]['delta'])
    bs=dcf.evaluate(1,materials[1]['keys'],materials[1]['prg'],point,materials[1]['delta'])
    dcf_errors=int(np.count_nonzero((bc^bs)!=(base<H)))
    a,b=ROT(0,n),ROT(1,n)
    rounds=0
    try:
        while not (a.ready() and b.ready()):
            progressed=False
            for source,dest in ((a,b),(b,a)):
                data=source.outbound()
                if data:
                    dest.feed(data);progressed=True
            rounds+=1
            if not progressed or rounds>100:
                raise RuntimeError('ROT 正确性检查未推进')
        am,bm=a.materials(),b.materials()
        errors=0
        for send,receive in ((am,bm),(bm,am)):
            pairs,_,_=send
            _,choices,selected=receive
            for i,q in enumerate(choices):
                errors+=int(pairs[i*32+int(q)*16:i*32+(int(q)+1)*16]!=selected[i*16:(i+1)*16])
        sid=secrets.token_bytes(16)
        messages=np.frombuffer(secrets.token_bytes(n*8),dtype='<u4').reshape(n,2)
        # 验收在线选择修正接口，同时覆盖所选消息的 0/1 两种情况。
        correction_errors=0
        for direction,send,receive in ((0,am,bm),(1,bm,am)):
            choices=np.arange(n,dtype=np.uint8)&1
            corrections=choices^receive[1]
            encoded=encode_ot(messages,send[0],corrections,sid,direction)
            decoded=decode_ot(encoded,receive[2],choices,sid,direction)
            correction_errors+=int(np.count_nonzero(decoded!=messages[np.arange(n),choices]))
        return {'类别':'真实构件正确性检查','dcf_elements':n,'dcf_errors':dcf_errors,
                'rot_directional_instances':n*2,'rot_errors':errors,'rot_correction_errors':correction_errors,
                'dcf_party_prefix_key_bytes':dcf.key_bytes,'entropy':'secrets / Windows BCryptGenRandom',
                '注意':'该本机双实例检查仅为正确性验收；正式在线计时由两个独立进程发送真实网络记录。'}
    finally:
        a.close();b.close()
