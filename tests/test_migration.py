import json
from pathlib import Path
import numpy as np
from common import ROOT, LOCAL, NATIVE_DIR
from compare_real_boundary import accepted
from good_event import evaluate
from workloads.boundary_payload import load_boundary

def test_bundled_workload_and_external_backend_paths():
    p=load_boundary(ROOT/'results/workloads/yolov8s_bus_model0_f12_verified.npz')
    assert p['x_int'].shape==(4096,27)
    assert p['metadata']['original_activation']=='SiLU'
    assert ROOT not in NATIVE_DIR.parents
    assert all((NATIVE_DIR/name).is_file() for name in ('shiyan_dcf.dll','shiyan_rot.dll','shiyan_sci.dll'))

def test_g_true_does_not_accept_wrong_protocol_output():
    p=dict(x_int=np.array([[0]]), W_int=np.array([[0]]), b_int=np.array([0]), metadata={})
    g=evaluate(p,[0],66,[],np.array([123.]))
    assert g['G'] is True  # This predicate does not check return semantics.
    row=dict(failures=0,conversion_errors=1,relu_errors=1,carry_errors=0,ckks_return_grid_errors=1,
             sign_check_available=True,sign_errors=0,integer_reference_errors={'conversion':1,'relu':1,'carry':0,'return':1,'sign':0})
    assert not accepted(row)
