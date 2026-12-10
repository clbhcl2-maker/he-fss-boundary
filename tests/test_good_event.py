import numpy as np
import pytest
from good_event import evaluate,incomplete_observation


def payload(w,b=0):
    return {'x_int':np.array([[1]],dtype=np.int64),'W_int':np.array([[w]],dtype=np.int64),
            'b_int':np.array([b],dtype=np.int64),'metadata':{'layer_name':'test'}}


@pytest.mark.parametrize('w,grid_n,ok',[(0,0,True),(2048,2048,False),(1024,2048,False),(1024,-512,False),(1024,1025,True)])
def test_strict_margin_not_rounding_agreement(w,grid_n,ok):
    result=evaluate(payload(w),[grid_n << 54],66,[],np.array([0.]))
    assert result['G']==ok
    assert result['conditions']['margin']==ok


def test_signed_range_and_representation():
    result=evaluate(payload(0,1<<31),[(1<<31)<<66],66,
                    [{'valid':False,'stage':'test','affected_indices':[0]}],np.array([0.]))
    assert result['failed_elements_by_condition']=={'representation':1,'signed_range':1,'margin':0}
    assert result['failures'][0]['reference_integer']==1<<31


def test_failure_is_distinct_from_interruption():
    p=payload(0);p['z_int']=np.array([0])
    failed=incomplete_observation(p,ValueError('scale out of bounds'),'CKKS输入与仿射')
    assert failed['G'] is False
    assert failed['failed_elements_by_condition']['representation']==1
    interrupted=incomplete_observation(p,TimeoutError('network timeout'))
    assert interrupted['G'] is None
    assert interrupted['conditions']['margin'] is None


def test_compressed_exact_values_survive(tmp_path):
    import gzip,json
    from run_good_event import save_coordinates
    path=tmp_path/'coordinates.json.gz'
    values=[{'difference_numerator':str(2**100+1),'mu':0.25}]
    save_coordinates(path,values)
    assert json.loads(gzip.decompress(path.read_bytes()))==values
    assert not path.with_suffix('.gz.tmp').exists()
