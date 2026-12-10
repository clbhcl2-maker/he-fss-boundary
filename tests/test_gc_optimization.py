import secrets
import numpy as np
from optimized_conversion import NativeProductPads,centre_send,centre_receive,rounding_quotient_reference
from finite_conversion import pad64
from native_backends import ROT

def test_exact_quotient_remainder_rounding():
    for shift in range(1,9):
        half=1<<(shift-1)
        for v in range(-2048,2049):
            reference=(abs(v)+half)>>shift
            if v<0:reference=-reference
            assert rounding_quotient_reference(v,shift)==reference

def test_centre_threshold_decomposition():
    for q in (3,5,7,17,31):
        h=(q+1)//2
        for a in range(q):
            for b in range(q):
                total=a+b;canonical=total%q
                reference=canonical if canonical<h else canonical-q
                assert total-q*int(total>=h)-q*int(total>=q+h)==reference

def real_rot(n):
    a,b=ROT(0,n),ROT(1,n)
    while not(a.ready() and b.ready()):
        for sender,receiver in ((a,b),(b,a)):
            data=sender.outbound()
            if data:receiver.feed(data)
    return a,b

def test_native_hmac_bitwise_matches_python():
    n=64;q=1099511480321;native=NativeProductPads();a,b=real_rot(n)
    try:
        am,bm=a.materials(),b.materials();choices=np.array([i%2 for i in range(n)],dtype=np.uint8)
        corrections=choices^bm[1];sid=secrets.token_bytes(16)
        messages=np.frombuffer(secrets.token_bytes(n*16),dtype='<u8').copy().reshape(n,2)%q
        expected=messages.copy()
        for i in range(n):
            for branch in (0,1):
                key_branch=branch^int(corrections[i]);key=am[0][i*32+key_branch*16:i*32+(key_branch+1)*16]
                expected[i,branch]^=np.uint64(pad64(key,sid,i,branch,q))
        native.mask(messages,am[0],corrections,sid,q)
        assert np.array_equal(messages,expected)
        plain=native.unmask(messages,bm[2],choices,sid,q)
        wanted=np.array([int(expected[i,int(x)])^pad64(bm[2][i*16:(i+1)*16],sid,i,int(x),q) for i,x in enumerate(choices)],dtype=np.uint64)
        assert np.array_equal(plain,wanted)
    finally:a.close();b.close()

def test_centre_128_reshare_with_real_rot_all_choices():
    q=1099511480321;n=32;rot_c,rot_s=real_rot(n*2)
    try:
        cm,sm=rot_c.materials(),rot_s.materials();sid=secrets.token_bytes(16)
        flags_c=np.array([(i//2)%2 for i in range(2*n)],dtype=np.uint8)
        flags_s=np.array([i%2 for i in range(2*n)],dtype=np.uint8)
        x_c=np.array([secrets.randbelow(q) for _ in range(n)],dtype=np.uint64)
        x_s=np.array([secrets.randbelow(q) for _ in range(n)],dtype=np.uint64)
        left,data=centre_send(x_c,flags_c,q,cm[0],flags_s^sm[1],sid)
        right=centre_receive(x_s,flags_s,q,sm[2],sid,data)
        for i in range(n):
            reconstructed=(int.from_bytes(left[16*i:16*(i+1)],'little')+int.from_bytes(right[16*i:16*(i+1)],'little'))%(1<<128)
            expected=(int(x_c[i])+int(x_s[i])-q*int(flags_c[2*i]^flags_s[2*i])-q*int(flags_c[2*i+1]^flags_s[2*i+1]))%(1<<128)
            assert reconstructed==expected
    finally:rot_c.close();rot_s.close()
