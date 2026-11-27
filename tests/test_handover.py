"""Physical end-to-end acceptance and a deliberately ungraspable negative control."""
from copy import deepcopy

import numpy as np
import pytest
import yaml

from r1_handover.handover import StageFailure, Teacher, prepare
from r1_handover.kinematics import ArmIK
from r1_handover.scene import ROOT

pytestmark = pytest.mark.legacy


@pytest.fixture(scope='module')
def task_cfg():
    return yaml.safe_load((ROOT/'configs/task2.yaml').read_text())


def test_ik_does_not_edit_running_world(tmp_path, task_cfg):
    scene = prepare(ROOT/'configs/scene.yaml', task_cfg, tmp_path)
    before = scene.data.qpos.copy()
    ik = ArmIK(scene, 'left', task_cfg['grasp']['left_offset_in_hand'])
    ik.solve(np.array(scene.metadata['bottle_initial_pos'])+[0, 0, .045])
    assert np.array_equal(before, scene.data.qpos)
    assert scene.model.neq == 10


def test_physical_pick_handover_and_place(tmp_path, task_cfg):
    scene = prepare(ROOT/'configs/scene.yaml', task_cfg, tmp_path)
    teacher = Teacher(scene, task_cfg, tmp_path)
    teacher.run()
    result = teacher.save(True)
    assert all(check['passed'] for check in result['checks'])
    assert result['human_accepted'] is False and result['dataset_eligible'] is False
    assert result['max_penetration_m'] < .002
    assert not result['numeric_warnings']
    held = [row for row in teacher.rows if row['stage'] == 'right_independent_hold']
    assert len(held) == 50
    assert all(row['hand_normal_force_N'][0].sum() == 0 for row in held)
    assert all(row['table_normal_force_N'] == 0 for row in held)
    assert scene.contacts()['bottle_total_normal_force_N'] == pytest.approx(.12*9.81, rel=.08)
    assert np.asarray(scene.contacts()['hand_normal_force_N']).sum() == 0
    assert teacher.bottle_axis[2] > .98


def test_no_finger_closure_cannot_be_reported_as_success(tmp_path, task_cfg):
    cfg = deepcopy(task_cfg)
    cfg['grasp']['closed'] = cfg['grasp']['open']
    scene = prepare(ROOT/'configs/scene.yaml', cfg, tmp_path)
    teacher = Teacher(scene, cfg, tmp_path)
    with pytest.raises(StageFailure, match='left_upper_three_finger_grip'):
        teacher.run()
    result = teacher.save(False, 'Negative control: no finger closure')
    assert result['physics_passed'] is False
    assert result['checks'][-1]['passed'] is False
    assert (tmp_path/'trajectory.npz').is_file()
    assert (tmp_path/'contacts.jsonl').is_file()
