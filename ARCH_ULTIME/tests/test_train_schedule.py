from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train import batch_size_for_step


def test_batch_schedule_edges():
    cfg={'batch_size':4,'batch_size_schedule':[{'end_step':650,'batch_size':8},{'end_step':1700,'batch_size':4}]}
    assert batch_size_for_step(cfg,1)==8
    assert batch_size_for_step(cfg,650)==8
    assert batch_size_for_step(cfg,651)==4
    assert batch_size_for_step(cfg,1700)==4
    assert batch_size_for_step(cfg,1701)==4


def test_legacy_constant_batch_size():
    assert batch_size_for_step({'batch_size':3},99)==3
