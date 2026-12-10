"""新的 64 位消息 OT 适配必须用真实 ROT 材料验收。"""
import secrets
import numpy as np
from native_backends import ROT
from finite_conversion import product_send,product_receive

def test_private_field_product_ot():
    q=1099511480321
    count=8
    sk=np.array([0,1,q-1,q//2,*[secrets.randbelow(q) for _ in range(4)]],dtype=np.uint64)
    cipher=np.array([q-1,0,1,q//2,*[secrets.randbelow(q) for _ in range(4)]],dtype=np.uint64)
    a,b=ROT(0,count*40),ROT(1,count*40)
    try:
        while not(a.ready() and b.ready()):
            for sender,receiver in ((a,b),(b,a)):
                data=sender.outbound()
                if data:receiver.feed(data)
        am,bm=a.materials(),b.materials()
        bits=((cipher[:,None]>>np.arange(40,dtype=np.uint64)[None,:])&1).astype(np.uint8).ravel()
        sid=secrets.token_bytes(16)
        s0,data=product_send(sk,q,am[0],bits^bm[1],sid)
        s1=product_receive(data,bm[2],bits,sid,q)
        expected=np.array([int(x)*int(y)%q for x,y in zip(sk,cipher)],dtype=np.uint64)
        assert np.array_equal((s0+s1)%q,expected)
    finally:
        a.close();b.close()
