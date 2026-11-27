from copy import deepcopy

import pytest
import yaml

from r1_handover.scene import ROOT
from r1_handover.task_motion import lateral_motion


def test_default_left_and_historical_right_have_opposite_world_directions():
    task = yaml.safe_load((ROOT/'configs/task2_left_five_finger.yaml').read_text())
    assert lateral_motion(task) == ('left', .05, .012)
    old = deepcopy(task)
    old['motion'].pop('lateral_direction')
    old['motion']['rightward_distance'] = old['motion'].pop('lateral_distance')
    old['validation']['rightward_tolerance_m'] = old['validation'].pop('lateral_tolerance_m')
    assert lateral_motion(old) == ('right', -.05, .012)


@pytest.mark.parametrize('change', [
    {'lateral_direction': 'image_left'}, {'lateral_distance': -.05},
    {'lateral_distance': float('nan')}, {'lateral_distance': .01}, {'rightward_distance': .05},
])
def test_ambiguous_or_invalid_direction_cannot_silently_be_scored(change):
    task = yaml.safe_load((ROOT/'configs/task2_left_five_finger.yaml').read_text())
    task['motion'].update(change)
    with pytest.raises(ValueError):
        lateral_motion(task)
