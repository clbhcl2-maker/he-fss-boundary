"""Local numerical diagnosis only; never used as protocol timing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import tenseal as ts
from tenseal import sealapi as seal
import tenseal.sealapi.util as util
from workloads.boundary_payload import load_boundary
from common import write_json, ROOT


def diagnose():
    p=load_boundary(ROOT/'results/workloads/yolov8s_bus_model0_f12_verified.npz')
    x,w,b=[p[k].astype(float)/4096 for k in ('x_int','W_int','b_int')]
    exact=(x*w).sum(1)+b
    results=[]
    for input_bits,output_bits in [(30,30),(40,30),(40,34),(42,38),(44,38)]:
        ctx=ts.context(ts.SCHEME_TYPE.CKKS,8192,coeff_mod_bit_sizes=[40,40,40],n_threads=1)
        native=ctx.seal_context().data
        encoder=seal.CKKSEncoder(native);ev=seal.Evaluator(native)
        primes=seal.CoeffModulus.Create(8192,[40,40,40])
        ct=None
        for j in range(x.shape[1]):
            term=ts.ckks_vector(ctx,x[:,j].tolist(),scale=2**input_bits).ciphertext()[0]
            pt=seal.Plaintext()
            encoder.encode(w[:,j].tolist(),float(primes[1].value())*2**(output_bits-input_bits),pt)
            ev.multiply_plain_inplace(term,pt)
            if ct is None:ct=term
            else:ev.add_inplace(ct,term)
        ev.rescale_to_next_inplace(ct)
        pt=seal.Plaintext();encoder.encode(b.tolist(),ct.parms_id(),ct.scale,pt);ev.add_plain_inplace(ct,pt)
        decrypted=seal.Plaintext()
        seal.Decryptor(native,ctx.secret_key().data).decrypt(ct,decrypted)
        decoded=np.array(encoder.decode_double(decrypted))
        q=primes[0].value()
        coeff=np.array(util.inverse_ntt_negacyclic_harvey([decrypted.data(i) for i in range(8192)],
                        util.NTTTables(13,seal.Modulus(q))),dtype=np.int64)
        centred=np.where(coeff>q//2,coeff-q,coeff)
        rounded=np.copysign(np.floor(abs(decoded*4096)+.5),decoded).astype(np.int64)
        row=dict(input_bits=input_bits,output_bits=output_bits,
                 float_affine_error=float(abs(decoded-exact).max()),
                 grid_errors=int(np.count_nonzero(rounded!=p['z_int'])),
                 centred_coefficient_fraction_of_half_modulus=float(abs(centred).max()/(q/2)),
                 max_index=int(np.argmax(abs(decoded-exact))))
        results.append(row);print(row,flush=True)
    write_json(OUTPUT/'precision_diagnosis.json',results)


if __name__=='__main__':diagnose()
