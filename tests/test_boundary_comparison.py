"""Statistics unit fixtures, not measured experiment results."""
import statistics
import pytest
from compare_real_boundary import statistics_rows


def fixture_rows():
    rows=[]
    for scheme in ('dcf_ot','sci'):
        for rtt in (0,80):
            for i in range(25):
                value=99999 if i<5 else i-5
                rows.append(dict(activation=scheme,target_rtt_ms=rtt,warmup=i<5,batch=4096,
                    failures=0,conversion_errors=0,relu_errors=0,carry_errors=0,ckks_return_grid_errors=0,
                    sign_check_available=scheme=='dcf_ot',sign_errors=0 if scheme=='dcf_ot' else None,
                    integer_reference_errors=dict(conversion=0,relu=0,carry=0,**{'return':0,'sign':None}),
                    online_ms=value,online_bytes=2048,online_dependency_batches=19,
                    relu_only_online_ms=value/2,relu_only_online_bytes=1024,relu_only_dependency_batches=3))
    return rows


def test_warmup_excluded_and_sample_sd():
    result=statistics_rows(fixture_rows())
    assert len(result)==8
    assert result[0]['online_ms_mean']==9.5
    assert result[0]['online_ms_sample_sd']==statistics.stdev(range(20))
    assert result[0]['online_KiB_mean']==2
    assert result[4]['online_KiB_mean']==1


def test_incomplete_or_failed_groups_rejected():
    rows=fixture_rows()
    with pytest.raises(ValueError):statistics_rows(rows[:-1])
    rows[-1]['integer_reference_errors']['conversion']=1
    with pytest.raises(ValueError):statistics_rows(rows)
