"""精确环算术及 OT 代数的功能参考；不构成安全协议。"""
import secrets
from fractions import Fraction
from random import Random

M = 1 << 32
H = M >> 1

def center(z):
    z = int(z) % M
    return z if z < H else z - M

def relu(z):
    return max(center(z), 0) % M

def round_away(x):
    x = Fraction(x)
    sign = -1 if x < 0 else 1
    return sign * ((2 * abs(x.numerator) + x.denominator) // (2 * x.denominator))

def circular_nonnegative(n, r):
    a0, a1 = r, (r + H) % M
    return int(n < a0) ^ int(n < a1) ^ int(a1 < a0)

def mux_messages(z, bit, pad):
    return ((bit*z-pad) % M, ((1-bit)*z-pad) % M)

def functional_check():
    rng = Random(20261011)
    cases = [0,1,H-1,H,H+1,M-1] + [rng.randrange(M) for _ in range(4096)]
    count = errors = wrapped = 0
    choices = set()
    for z in cases:
        # 非确定性一次性秘密；该函数仅用于代数验收。
        zc = secrets.randbits(32)
        zs = (z-zc) % M
        for r in [0, H-1, H, M-1, secrets.randbits(32)]:
            n = (z+r) % M
            bit = circular_nonnegative(n, r)
            wrapped += int(z+r >= M)
            for bc in (0,1):
                bs = bit ^ bc
                r1, r2 = secrets.randbits(32), secrets.randbits(32)
                ms = mux_messages(zs,bs,r1)
                mc = mux_messages(zc,bc,r2)
                # 明确的功能选择，绝不能把本行计为安全 OT。
                yc, ys = (ms[bc]+r2)%M, (r1+mc[bs])%M
                errors += int((yc+ys)%M != relu(z))
                errors += int(bit != int(center(z)>=0))
                choices.add((bc,bs))
                count += 1
    return {'类别':'功能参考','检查实例数':count,'错误数':errors,
            '遮罩绕回实例数':wrapped,'双向选择组合':sorted(choices),
            '注意':'普通比较和数组选择仅存在于独立参考；不报告其安全 ReLU 时延。'}
