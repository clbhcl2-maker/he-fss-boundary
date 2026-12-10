"""Timing-external observations of FV8.4 §6.2/6.6; no protocol decisions."""
import math
import numpy as np


def inspect_cipher(context,encoded,label,n,expected_scale=None):
    """Only public metadata and invalid-coordinate indices leave this helper."""
    import tenseal as ts
    from tenseal import sealapi as seal
    try:
        vector=ts.ckks_vector_from(context,encoded)
        ct=vector.ciphertext()[0]
        native=context.seal_context().data
        level=native.get_context_data(ct.parms_id())
        bits=level.total_coeff_modulus_bit_count()
        scale=float(ct.scale)
        valid=bool(seal.is_valid_for(ct,native)) and ct.size()==2 and ct.is_ntt_form() and math.isfinite(scale) and scale>0 and math.log2(scale)<bits
        if expected_scale is not None:valid=valid and scale==expected_scale
        indices=[]
        if context.is_private():
            values=np.asarray(vector.decrypt())
            if len(values)!=n:valid=False
            else:indices=np.flatnonzero(~np.isfinite(values)).tolist()
        return {'stage':label,'valid':bool(valid and not indices),'scale':scale,
                'modulus_bits':bits,'ciphertext_size':ct.size(),'ntt':ct.is_ntt_form(),
                'affected_indices':indices if valid else list(range(n)),
                'decryption_checked':context.is_private()}
    except Exception as exc:
        return {'stage':label,'valid':False,'affected_indices':list(range(n)),
                'error':f'{type(exc).__name__}: {exc}'}


def evaluate(payload,unrounded,shift,representation,returned):
    """Compare exact rational grid values, with no float epsilon tolerance.

    actual grid=U/2^shift; reference grid=acc/4096.
    mu=(2048-|acc-4096*t|)/4096.
    """
    if shift<12:raise ValueError('observer requires shift>=12')
    x,w,b=(payload[k].astype(object) for k in ('x_int','W_int','b_int'))
    accum=(x*w).sum(1)+b*4096
    n=len(accum);factor=1<<(shift-12);denominator=1<<shift
    invalid=set()
    for item in representation:
        if not item['valid']:invalid.update(item.get('affected_indices',range(n)))
    invalid.update(np.flatnonzero(~np.isfinite(returned)).tolist())
    counts={'representation':len(invalid),'signed_range':0,'margin':0}
    failed=[];coordinates=[]
    for j,(a,u) in enumerate(zip(accum,unrounded)):
        a=int(a);u=int(u)
        t=(1 if a>=0 else -1)*((abs(a)+2048)//4096)
        mu_n=2048-abs(a-4096*t)
        difference=u-a*factor
        range_ok=-(1<<31)<=t<(1<<31)
        margin_ok=abs(difference)<mu_n*factor
        conditions={'representation':j not in invalid,'signed_range':range_ok,'margin':margin_ok}
        counts['signed_range']+=not range_ok;counts['margin']+=not margin_ok
        entry={'index':j,'reference_integer':t,'reference_z':a/(4096**2),
               'actual_z':u/(denominator*4096),'scaled_epsilon_tot':difference/denominator,
               'mu':mu_n/4096,'actual_decode_numerator':str(u),
               'reference_accumulator':str(a),'difference_numerator':str(difference),
               'margin_numerator_same_denominator':str(mu_n*factor),
               'return_actual':float(returned[j]),'return_reference':max(t,0)/4096,
               'conditions':conditions}
        coordinates.append(entry)
        if not all(conditions.values()):failed.append(entry)
    if len(unrounded)!=n or len(returned)!=n:raise ValueError('observation length mismatch')
    return {'G':not any(counts.values()),'layer':payload['metadata'].get('layer_name','model.0'),
            'elements':n,'scope':'one selected Conv+BN boundary and its return; not a complete YOLO chain',
            'conditions':{k:v==0 for k,v in counts.items()},'failed_elements_by_condition':counts,
            'failed_elements_union':len(failed),'failures':failed,'representation_checks':representation,
            'actual_grid_denominator':str(denominator),'strict_exact_integer_comparison':True,
            'max_abs_scaled_epsilon_tot':max(abs(r['scaled_epsilon_tot']) for r in coordinates),
            'min_mu':min(r['mu'] for r in coordinates),
            'min_margin_slack_grid':min((int(r['margin_numerator_same_denominator'])-abs(int(r['difference_numerator'])))/denominator for r in coordinates),
            'max_error_margin_ratio':max((abs(int(r['difference_numerator']))/int(r['margin_numerator_same_denominator'])
                                         for r in coordinates if int(r['margin_numerator_same_denominator'])>0),default=None),
            'coordinates':coordinates}


def incomplete_observation(payload,error,stage=None):
    """A diagnosed CKKS failure falsifies G; unrelated interruption is unknown."""
    text=str(error)
    markers=('scale out of bounds','scale mismatch','invalid ciphertext','decryption failed',
             '实际 CKKS 输入表示','CKKS 私钥','回流密文长度错误')
    ckks_failure=any(marker in text for marker in markers)
    reference=payload['z_int']
    range_bad=np.flatnonzero((reference<-(1<<31)) | (reference>=(1<<31))).tolist()
    n=len(reference)
    failures=[]
    if ckks_failure:
        failures=[{'index':j,'condition':'representation','reference_integer':int(reference[j]),
                   'actual':None,'reason':'CKKS operation failed; no valid decoded value',
                   'stage':stage} for j in range(n)]
    return {'G':False if ckks_failure or range_bad else None,'elements':n,
            'conditions':{'representation':False if ckks_failure else None,
                          'signed_range':not range_bad,'margin':None},
            'failed_elements_by_condition':{'representation':n if ckks_failure else 0,
                                           'signed_range':len(range_bad),'margin':0},
            'unknown_elements_by_condition':{'representation':0 if ckks_failure else n,
                                            'signed_range':0,'margin':n},
            'failures':failures,'reason':text,'failure_stage':stage,
            'counting_note':'Representation failure affects the batch; margin unknown is not counted as zero observed failures.'}
