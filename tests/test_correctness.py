from integer_reference import functional_check, center, relu, round_away
from fractions import Fraction

def test_integer_reference():
    result=functional_check()
    assert result['错误数']==0
    assert result['双向选择组合']==[(0,0),(0,1),(1,0),(1,1)]
    assert center(1<<31)==-(1<<31)
    assert relu(1<<31)==0
    assert round_away(Fraction(-1,2))==-1
    assert round_away(Fraction(1,2))==1

def test_channel_rejects_tampering_and_replay():
    import socket
    import secrets
    import pytest
    from secure_channel import Channel,HEADER
    from transport import recv_frame,send_frame
    from cryptography.exceptions import InvalidTag
    a,b=socket.socketpair()
    sid=secrets.token_bytes(16)
    c,s=Channel(a,'C',sid),Channel(b,'S',sid)
    material=(secrets.token_bytes(32),secrets.token_bytes(4))
    c.set_tx(material);s.set_rx(material)
    c.send(6,protected=b'test')
    frame=recv_frame(b)
    changed=bytearray(frame);changed[-1]^=1
    send_frame(a,bytes(changed))
    with pytest.raises(InvalidTag):
        s.receive(6)
    # 认证失败未增加期望序号；合法原始帧通过。
    send_frame(a,frame)
    assert s.receive(6)[1]==b'test'
    send_frame(a,frame)
    with pytest.raises(ValueError):
        s.receive(6)
    a.close();b.close()

def test_session_direction_binding_and_identity():
    import secrets
    import pytest
    from cryptography.exceptions import InvalidSignature
    from secure_channel import identity,keygen,encaps,decaps,derivation,reverse_binding
    private,pub,_=identity()
    pkc,skc=keygen();pks,sks=keygen()
    cts,sss=encaps(pkc);ctc,ssc=encaps(pks)
    assert decaps(skc,cts)==sss and decaps(sks,ctc)==ssc
    sid=secrets.token_bytes(16)
    assert derivation(sss,sid,pkc,pks,cts,0)!=derivation(sss,sid,pkc,pks,cts,1)
    assert derivation(sss,sid,pkc,pks,cts,0)!=derivation(sss,secrets.token_bytes(16),pkc,pks,cts,0)
    signed=private.sign(reverse_binding(sid,pkc,pks,cts,ctc))
    private.public_key().verify(signed,reverse_binding(sid,pkc,pks,cts,ctc))
    with pytest.raises(InvalidSignature):
        private.public_key().verify(signed,reverse_binding(sid,pkc,pks,cts,bytes(len(ctc))))
