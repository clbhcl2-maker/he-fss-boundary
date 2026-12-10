import json
import numpy as np
import pytest
from workloads.boundary_payload import load_boundary, verify_boundary


def sample(tmp_path, **overrides):
    # Exact negative half-grid rounds away from zero; two real product terms.
    a = dict(x_int=np.array([[1, 1], [4096, 0]], dtype=np.int64),
             W_int=np.array([[-2048, 0], [4096, 4096]], dtype=np.int64),
             b_int=np.array([0, -8192], dtype=np.int64))
    a.update(overrides)
    for key in ('x', 'W', 'b'):
        a[key+'_float'] = a[key+'_int']/4096
    p = tmp_path/'payload.npz'
    np.savez(p, **a, metadata_json=np.array(json.dumps(dict(f=12,k=32))))
    return p


def test_exact_signed_reference_and_no_wrap(tmp_path):
    payload = load_boundary(sample(tmp_path))
    assert payload['z_int'].tolist() == [-1, -4096]
    with pytest.raises(ValueError, match='affine/domain'):
        load_boundary(sample(tmp_path, b_int=np.array([0, 2147483647], dtype=np.int64)))


def test_mismatch_not_hidden_by_protocol_reference(tmp_path):
    payload = load_boundary(sample(tmp_path))
    result = verify_boundary(payload, np.array([0, 2**32-4096], dtype=np.uint32),
                             np.array([0, 0],dtype=np.uint32),
                             np.array([1, 0],dtype=np.uint8),np.array([0., 0.]))
    assert result['integer_reference_errors'] == {'conversion':1,'relu':0,'sign':1,'return':0}
    assert result['integer_reference_failures'][0]['expected'] == -1


def test_no_silent_batch_truncation(tmp_path):
    with pytest.raises(ValueError, match='no implicit slicing'):
        load_boundary(sample(tmp_path, x_int=np.zeros((4097,2),dtype=np.int64),
                             W_int=np.zeros((4097,2),dtype=np.int64),
                             b_int=np.zeros(4097,dtype=np.int64)))
