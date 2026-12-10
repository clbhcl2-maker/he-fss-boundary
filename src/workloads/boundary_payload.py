"""Validated public dot-product inputs; no protocol shares or keys."""
import json
from pathlib import Path
import numpy as np
from workloads.yolo_boundary import fixed_affine, quantize, sha256


def load_boundary(path):
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        if (meta.get("f"), meta.get("k")) != (12, 32):
            raise ValueError("load: expected f=12,k=32")
        arrays = {key: data[key].copy() for key in
                  ("x_int", "W_int", "b_int", "x_float", "W_float", "b_float")}
    x, w, b = (arrays[key] for key in ("x_int", "W_int", "b_int"))
    if x.ndim != 2 or x.shape != w.shape or b.shape != (len(x),):
        raise ValueError(f"load: expected x,W:[d,K], b:[d]; got {x.shape},{w.shape},{b.shape}")
    if not 1 <= len(x) <= 4096 or x.shape[1] < 1:
        raise ValueError(f"load: d must be 1..4096 and K positive; got {x.shape}; no implicit slicing")
    for key, a in arrays.items():
        bad = ~np.isfinite(a)
        if key.endswith("_int"):
            if a.dtype.kind not in "iu":
                raise ValueError(f"load: {key} must have integer dtype")
            bad |= (a < -(1 << 31)) | (a >= (1 << 31))
        if bad.any():
            index = tuple(np.argwhere(bad)[0])
            raise ValueError(f"load/domain: {key}{index}={a[index]}")
    for key in ("x", "W", "b"):
        a, f = arrays[key+"_int"], arrays[key+"_float"]
        if a.shape != f.shape or not np.array_equal(a, quantize(f)):
            raise ValueError(f"load: inconsistent {key}_float and {key}_int")
    z = fixed_affine(x, w, b)
    bad = (z < -(1 << 31)) | (z >= (1 << 31))
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise ValueError(f"affine/domain: z_int[{j}]={z[j]} outside signed k32")
    return dict(arrays, z_int=z,
                z_float=(arrays["x_float"]*arrays["W_float"]).sum(axis=1)+arrays["b_float"],
                path=str(path), sha256=sha256(path), metadata=meta)


def verify_boundary(payload, z, y, beta, decoded):
    """Timing-external checks against noise-free Q12 and original float data."""
    reference = payload["z_int"]
    expected = np.maximum(reference, 0)
    signed_z = z.astype(np.int64)
    signed_z[signed_z >= (1 << 31)] -= 1 << 32
    grid = np.copysign(np.floor(np.abs(decoded*4096)+0.5), decoded).astype(np.int64)
    checks = {
        "conversion": (signed_z, reference),
        "relu": (y.astype(np.int64), expected),
        "return": (grid, expected),
    }
    if beta is not None:
        checks["sign"]=(beta.astype(np.int64), (reference >= 0).astype(np.int64))
    exact_unrounded = ((payload["x_int"].astype(object)*payload["W_int"].astype(object)).sum(axis=1)
                       +payload["b_int"].astype(object)*4096)
    counts, failures = {}, []
    if beta is None:counts['sign']=None
    for stage, (actual, wanted) in checks.items():
        indices = np.flatnonzero(actual != wanted)
        counts[stage] = len(indices)
        for j in indices:
            failures.append(dict(stage=stage, index=int(j), actual=int(actual[j]),
                                 expected=int(wanted[j]), affine_float=float(payload["z_float"][j]),
                                 fixed_unrounded_grid=float(exact_unrounded[j]/4096),
                                 rounding_margin_grid=float(abs((exact_unrounded[j] % 4096)/4096-0.5))))
    return {
        "load_mode": "real_yolo_boundary", "workload_sha256": payload["sha256"],
        "reduction_length": payload["x_int"].shape[1],
        "integer_reference_errors": counts, "integer_reference_failures": failures,
        "float_relu_max_abs_error": float(np.max(np.abs(decoded-np.maximum(payload["z_float"], 0)))),
        "fixed_relu_max_abs_error": float(np.max(np.abs(decoded-expected/4096))),
    }


def validate_ckks_domain(payload, output_bits):
    """Public benchmark preflight in a larger modulus, before any private run."""
    from tenseal import sealapi as seal
    import tenseal.sealapi.util as util
    parameters=seal.EncryptionParameters(seal.SCHEME_TYPE.CKKS)
    parameters.set_poly_modulus_degree(8192)
    primes=seal.CoeffModulus.Create(8192,[60,40])
    parameters.set_coeff_modulus(primes)
    context=seal.SEALContext(parameters,True,seal.SEC_LEVEL_TYPE.TC128)
    encoder=seal.CKKSEncoder(context)
    values=(payload['x_int'].astype(float)/4096*payload['W_int'].astype(float)/4096).sum(1)+payload['b_int']/4096
    pt=seal.Plaintext()
    encoder.encode(values.tolist(),2**output_bits,pt)
    q=primes[0].value()
    coefficients=np.array(util.inverse_ntt_negacyclic_harvey([pt.data(i) for i in range(8192)],
                          util.NTTTables(13,seal.Modulus(q))),dtype=np.int64)
    centred=np.where(coefficients>q//2,coefficients-q,coefficients)
    target_q=seal.CoeffModulus.Create(8192,[40,40,40])[0].value()
    index=int(np.argmax(abs(centred)))
    maximum=int(abs(centred[index]))
    if maximum >= target_q//2:
        raise ValueError(f"CKKS affine coefficient/domain: index={index}, value={int(centred[index])}, limit={target_q//2}, scale=2^{output_bits}")
    accum=(payload['x_int'].astype(object)*payload['W_int'].astype(object)).sum(1)
    residues=np.array([int(v)%4096 for v in accum])
    return {'output_scale_bits':output_bits,'max_coefficient_index':index,
            'max_abs_coefficient':maximum,'half_modulus':target_q//2,
            'fraction_of_half_modulus':maximum/(target_q/2),
            'minimum_rounding_margin_grid':float(abs(residues/4096-.5).min()),
            'note':'Ideal public-data coefficient headroom; observed encrypted grid correctness is checked separately each trial.'}
