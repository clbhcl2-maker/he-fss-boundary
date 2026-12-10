"""真实 ML-KEM-768、HKDF-SHA256、AES-256-GCM 与 Ed25519 身份认证。"""
import hashlib
import secrets
import struct
import time
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pqcrypto.kem import ml_kem_768
from transport import send_frame, recv_frame

HEADER = struct.Struct('!4sB16s32sIIBQHI')
TLV = struct.Struct('!HI')
MAGIC = b'SYM1'
SPEC = hashlib.sha256(b'ShiYan-v1|k32|f12|ML-KEM-768|HKDF-SHA256|AES-256-GCM|Ed25519|independent-direction-kem').digest()
PK, CT, SIG, PUBLIC, ENCRYPTED, CLEAR, OT = range(1,8)
OT_DIGEST = 8
INIT_IDS = {PK,CT,SIG,OT,OT_DIGEST}
TYPES = {1:'客户端身份与公钥',2:'服务器身份与封装',3:'反向封装确认',
         4:'公开计算位置负载',5:'受保护返回位置',6:'遮罩输入交换',
         7:'OT选择修正',8:'OT消息回复',9:'OT初始化',10:'预处理交付',11:'边界完成同步'}

def tlvs(fields):
    return b''.join(TLV.pack(k,len(v))+v for k,v in sorted(fields.items()))

def parse_tlvs(data):
    fields={}
    offset=0
    while offset<len(data):
        if offset+TLV.size>len(data):
            raise ValueError('截断字段头')
        kind,n=TLV.unpack_from(data,offset)
        offset+=TLV.size
        if kind in fields or offset+n>len(data):
            raise ValueError('重复或截断字段')
        fields[kind]=data[offset:offset+n]
        offset+=n
    return fields

def inspect_frame(frame):
    magic,version,sid,spec,layer,instance,direction,seq,kind,size=HEADER.unpack_from(frame)
    if magic!=MAGIC or size!=len(frame)-HEADER.size:
        raise ValueError('无效帧')
    fields=parse_tlvs(frame[HEADER.size:])
    init=sum(TLV.size+len(v) for k,v in fields.items() if k in INIT_IDS)
    online=sum(TLV.size+len(v) for k,v in fields.items() if k not in INIT_IDS)
    # 混合帧的公共头只计一次，记到初始化；纯在线帧头记到在线。
    if init:
        init+=4+HEADER.size
    else:
        online+=4+HEADER.size
    if kind==9:
        init,online=len(frame)+4,0
    return {'event':('C' if direction==0 else 'S')+':'+str(seq),
            'type':TYPES.get(kind,str(kind)),'kind':kind,'sequence':seq,
            'phase':'初始化及在线' if init and online else ('初始化' if init else '在线'),
            'length':4+len(frame),'initialization_bytes':init,'online_bytes':online,
            'public_field_sizes':{str(k):len(v) for k,v in fields.items() if k!=ENCRYPTED},
            'protected':ENCRYPTED in fields,'nonce_bytes':12 if ENCRYPTED in fields else 0,
            'tag_bytes':16 if ENCRYPTED in fields else 0,'sid':sid.hex()}

def keygen():
    # 保留真正 ML-KEM 接口；1.0.0 使用 pqcrypto-mlkem/PQClean 的 Rust 绑定。
    return ml_kem_768.keygen()

def encaps(pk):
    return ml_kem_768.encaps(pk)

def decaps(sk,ct):
    return ml_kem_768.decaps(sk,ct)

def identity():
    t=time.perf_counter_ns()
    key=Ed25519PrivateKey.generate()
    pub=key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
    return key,pub,(time.perf_counter_ns()-t)/1e6

def hinit(sid,pkc,pks):
    return hashlib.sha256(b'init-v1|C|S|'+sid+SPEC+pkc+pks).digest()

def derivation(secret,sid,pkc,pks,ct,direction):
    info=b'record-v1|'+sid+bytes([direction])+hinit(sid,pkc,pks)+ct
    keymat=HKDF(algorithm=hashes.SHA256(),length=36,salt=SPEC,info=info).derive(secret)
    return keymat[:32],keymat[32:]

def first_binding(sid,pkc,public,ot=b''):
    base=b'auth-C-v1|'+sid+SPEC+pkc+hashlib.sha256(public).digest()
    return base+(b'|OT|'+ot if ot else b'')

def server_binding(sid,pkc,pks,cts,otc=b'',ots=b''):
    base=b'auth-S-v1|C|S|'+sid+SPEC+pkc+pks+cts
    return base+(b'|OT|'+otc+ots if otc or ots else b'')

def reverse_binding(sid,pkc,pks,cts,ctc):
    return b'auth-C-reverse-v1|C|S|'+sid+SPEC+pkc+pks+cts+ctc

class Channel:
    def __init__(self,sock,role,sid):
        self.sock,self.role,self.sid=sock,role,sid
        self.direction=0 if role=='C' else 1
        self.tx_seq=self.rx_seq=0
        self.tx_key=self.rx_key=None
        self.tx_prefix=self.rx_prefix=None
        self.events=[]
        self.last_received=None
        self.crypto_ns=0
        self.protocol_stage='建链与消息调度'

    def set_tx(self,material):
        self.tx_key,self.tx_prefix=material

    def set_rx(self,material):
        self.rx_key,self.rx_prefix=material

    def send(self,kind,fields=None,protected=None,deps=None,initialization_payload_bytes=0):
        if self.tx_seq >= (1<<32):
            raise ValueError('会话记录限额，必须重新建立新会话')
        fields=dict(fields or {})
        public=tlvs(fields)
        bodylen=len(public)+(TLV.size+12+16+len(protected) if protected is not None else 0)
        head=HEADER.pack(MAGIC,1,self.sid,SPEC,0,0,self.direction,self.tx_seq,kind,bodylen)
        if protected is not None:
            if self.tx_key is None:
                raise ValueError('方向密钥尚未建立')
            nonce=self.tx_prefix+self.tx_seq.to_bytes(8,'big')
            t=time.perf_counter_ns()
            cipher=AESGCM(self.tx_key).encrypt(nonce,protected,head+public)
            self.crypto_ns+=time.perf_counter_ns()-t
            fields[ENCRYPTED]=nonce+cipher
        frame=head+tlvs(fields)
        sent=time.perf_counter_ns()
        send_frame(self.sock,frame)
        event=inspect_frame(frame)
        if initialization_payload_bytes:
            event['initialization_bytes']+=initialization_payload_bytes
            event['online_bytes']-=initialization_payload_bytes
            event['phase']='初始化及在线'
            event['protected_initialization_payload_bytes']=initialization_payload_bytes
        event.update({'operation':'send','timestamp_ns':sent,'role':self.role,
                      'protocol_stage':self.protocol_stage,
                      'dependencies':deps if deps is not None else ([self.last_received] if self.last_received else [])})
        self.events.append(event)
        self.tx_seq+=1
        return event['event']

    def receive_raw(self):
        frame=recv_frame(self.sock)
        timestamp=time.perf_counter_ns()
        if len(frame)<HEADER.size:
            raise ValueError('截断帧')
        values=HEADER.unpack_from(frame)
        magic,version,sid,spec,layer,instance,direction,seq,kind,size=values
        if (magic,version,sid,spec,layer,instance,direction,seq)!=(MAGIC,1,self.sid,SPEC,0,0,1-self.direction,self.rx_seq):
            raise ValueError('会话、方向、序号或规格校验失败')
        if size!=len(frame)-HEADER.size:
            raise ValueError('长度校验失败')
        fields=parse_tlvs(frame[HEADER.size:])
        event=inspect_frame(frame)
        event.update({'operation':'receive','timestamp_ns':timestamp,'role':self.role,'dependencies':[]})
        event['protocol_stage']=self.protocol_stage
        self.events.append(event)
        self.last_received=event['event']
        return kind,fields,frame[:HEADER.size]

    def finish_receive(self,fields,head):
        payload=None
        if ENCRYPTED in fields:
            if self.rx_key is None:
                raise ValueError('未认证方向密钥')
            record=fields[ENCRYPTED]
            nonce=self.rx_prefix+self.rx_seq.to_bytes(8,'big')
            if record[:12]!=nonce:
                raise ValueError('nonce校验失败')
            public=tlvs({k:v for k,v in fields.items() if k!=ENCRYPTED})
            t=time.perf_counter_ns()
            payload=AESGCM(self.rx_key).decrypt(nonce,record[12:],head+public)
            self.crypto_ns+=time.perf_counter_ns()-t
        self.rx_seq+=1
        return payload

    def receive(self,expected):
        kind,fields,head=self.receive_raw()
        if kind!=expected:
            raise ValueError('消息类型不符')
        return fields,self.finish_receive(fields,head)

def combined_payload(payload,ot):
    return struct.pack('!II',len(payload),len(ot))+payload+ot

def split_payload(data):
    a,b=struct.unpack_from('!II',data)
    if len(data)!=8+a+b:
        raise ValueError('融合负载长度错误')
    return data[8:8+a],data[8+a:]

def initial_schedule(ch,sign_key,peer_pub,mode,public,reply,first_private,rot=None):
    """同安全构件、同字段；mode 控制独立帧或捎带，返回 S 已收到的首条私有负载。"""
    verify=Ed25519PublicKey.from_public_bytes(peer_pub)
    sid=ch.sid
    timings={}
    fused=mode in ('A2','A3')
    fuse_ot=mode=='A3'
    with_rot=rot is not None
    otc=b''
    digest_c=b''
    if ch.role=='C':
        if with_rot:
            otc=rot.outbound()
            digest_c=hashlib.sha256(otc).digest()
        pkc,skc=keygen()
        fields={PK:pkc,SIG:sign_key.sign(first_binding(sid,pkc,public,digest_c))}
        if with_rot:
            fields[OT_DIGEST]=digest_c
        if fuse_ot:
            fields[OT]=otc
        if fused:
            fields[PUBLIC]=public
        ch.send(1,fields)
        if with_rot and not fuse_ot:
            # 已被首包签名中的摘要绑定的公开基础 OT 点，最早独立发送。
            ch.send(9,{OT:otc})
        kind,fields,head=ch.receive_raw()
        if kind!=2:
            raise ValueError('缺少服务器封装')
        pks,cts=fields[PK],fields[CT]
        digest_s=fields.get(OT_DIGEST,b'')
        verify.verify(fields[SIG],server_binding(sid,pkc,pks,cts,digest_c,digest_s))
        ch.set_rx(derivation(decaps(skc,cts),sid,pkc,pks,cts,1))
        received_reply=ch.finish_receive(fields,head)
        if with_rot:
            if fuse_ot:
                ots=fields[OT]
            else:
                otfields,_=ch.receive(9)
                ots=otfields[OT]
            if hashlib.sha256(ots).digest()!=digest_s:
                raise ValueError('服务器公开 OT 字段认证失败')
            rot.feed(ots)
        ctc,ssc=encaps(pks)
        ch.set_tx(derivation(ssc,sid,pkc,pks,ctc,0))
        reverse={CT:ctc,SIG:sign_key.sign(reverse_binding(sid,pkc,pks,cts,ctc))}
        otbuffer=rot.outbound() if with_rot else b''
        outgoing=combined_payload(first_private,otbuffer) if fuse_ot else first_private
        ch.send(3,reverse,outgoing if fused else None,
                initialization_payload_bytes=8+len(otbuffer) if fuse_ot else 0)
        timings['local_key_ready_ns']=time.perf_counter_ns()
        if with_rot and not fuse_ot:
            ch.send(9,protected=otbuffer)
        if mode=='A1':
            # 反向确认与公开上传共享同一前置依赖；不添加人为确认等待。
            ch.send(4,{PUBLIC:public})
            _,received_reply=ch.receive(5)
            ch.send(6,protected=first_private)
        if received_reply!=reply:
            raise ValueError('公开返回位置负载不符')
        _,peer_private=ch.receive(6)
        if fuse_ot:
            peer_private,buffer=split_payload(peer_private)
            if buffer:
                rot.feed(buffer)
        elif with_rot:
            _,buffer=ch.receive(9)
            if buffer:
                rot.feed(buffer)
        return peer_private,timings
    kind,fields,head=ch.receive_raw()
    if kind!=1:
        raise ValueError('缺少客户端公钥')
    pkc=fields[PK]
    digest_c=fields.get(OT_DIGEST,b'')
    verify.verify(fields[SIG],first_binding(sid,pkc,public,digest_c))
    ch.finish_receive(fields,head)
    if fused and fields.get(PUBLIC)!=public:
        raise ValueError('公开上传位置负载不符')
    pks,sks=keygen()
    cts,sss=encaps(pkc)
    ch.set_tx(derivation(sss,sid,pkc,pks,cts,1))
    ots=b''
    digest_s=b''
    if with_rot:
        if fuse_ot:
            otc=fields[OT]
        else:
            otfields,_=ch.receive(9)
            otc=otfields[OT]
        if hashlib.sha256(otc).digest()!=digest_c:
            raise ValueError('客户端公开 OT 字段认证失败')
        rot.feed(otc)
        ots=rot.outbound()
        digest_s=hashlib.sha256(ots).digest()
    response={PK:pks,CT:cts,SIG:sign_key.sign(server_binding(sid,pkc,pks,cts,digest_c,digest_s))}
    if with_rot:
        response[OT_DIGEST]=digest_s
    if fuse_ot:
        response[OT]=ots
    ch.send(2,response,reply if fused else None)
    if with_rot and not fuse_ot:
        ch.send(9,{OT:ots})
    kind,fields,head=ch.receive_raw()
    if kind!=3:
        raise ValueError('缺少反向封装')
    ctc=fields[CT]
    verify.verify(fields[SIG],reverse_binding(sid,pkc,pks,cts,ctc))
    ch.set_rx(derivation(decaps(sks,ctc),sid,pkc,pks,ctc,0))
    timings['local_key_ready_ns']=time.perf_counter_ns()
    received_private=ch.finish_receive(fields,head)
    if fuse_ot:
        received_private,buffer=split_payload(received_private)
        if buffer:
            rot.feed(buffer)
    elif with_rot:
        _,buffer=ch.receive(9)
        if buffer:
            rot.feed(buffer)
    if mode=='A1':
        fields,_=ch.receive(4)
        if fields[PUBLIC]!=public:
            raise ValueError('公开上传位置负载不符')
        ch.send(5,protected=reply)
        _,received_private=ch.receive(6)
    otbuffer=rot.outbound() if with_rot else b''
    outgoing=combined_payload(first_private,otbuffer) if fuse_ot else first_private
    ch.send(6,protected=outgoing,initialization_payload_bytes=8+len(otbuffer) if fuse_ot else 0)
    if with_rot and not fuse_ot:
        ch.send(9,protected=otbuffer)
    return received_private,timings
