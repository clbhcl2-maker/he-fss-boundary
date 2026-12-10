"""Stored failed records are never promoted by resuming or summarizing."""
import csv
import pytest
from run_gc_optimization import run_full_variants,run_carry_variants
from statistics_tools import summarize

@pytest.mark.parametrize('runner,subdir',[(run_full_variants,'full_boundary'),(run_carry_variants,'carry_return')])
def test_failed_ablation_resume_refused(tmp_path,runner,subdir):
    folder=tmp_path/subdir;folder.mkdir()
    row=dict(optimization_variant='baseline',target_rtt_ms=0,run_index=0,failures=1)
    with (folder/'trials.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    with pytest.raises(RuntimeError,match='Existing failed trial retained'):
        runner(tmp_path,smoke=True)
    assert (folder/'trials.csv').read_text().count('baseline')==1

def test_failed_statistics_and_incomplete_formal_group_rejected(tmp_path):
    path=tmp_path/'trials.csv'
    path.write_text('warmup,failures,online_ms\nFalse,1,1.0\n')
    with pytest.raises(ValueError,match='Failed record'):summarize(tmp_path,functional=True)
    path.write_text('warmup,failures,online_ms\nFalse,0,1.0\n')
    with pytest.raises(ValueError,match='Incomplete formal'):summarize(tmp_path)
    rows=summarize(tmp_path,functional=True)
    assert rows[0]['n']==1 and rows[0]['sample_sd'] is None
    assert rows[0]['category']=='functional check only'
