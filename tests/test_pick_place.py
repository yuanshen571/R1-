"""Revised task: five physical contacts, natural ordering, left-only control and free placement."""
from copy import deepcopy

import numpy as np
import pytest
import yaml

from r1_handover.handover import StageFailure
from r1_handover.kinematics import ArmIK
from r1_handover.pick_place import LeftPickTeacher, prepare
from r1_handover.scene import ROOT


@pytest.fixture(scope='module')
def cfg():
    return yaml.safe_load((ROOT/'configs/task2_left_five_finger.yaml').read_text())


def test_midline_scene_and_ik_does_not_move_world(tmp_path, cfg):
    scene = prepare(ROOT/'configs/scene.yaml', cfg, tmp_path)
    before = scene.data.qpos.copy()
    assert scene.metadata['bottle_initial_pos'][1] == 0
    assert scene.model.neq == 10  # original finger couplings only, no bottle weld
    ik = ArmIK(scene, 'left', cfg['grasp']['left_offset_in_hand'])
    ik.solve([scene.metadata['bottle_initial_pos'][0], 0, .85], axis=[0, 0, -1])
    assert np.array_equal(scene.data.qpos, before)


def test_left_five_finger_pick_rightward_move_and_place(tmp_path, cfg):
    scene = prepare(ROOT/'configs/scene.yaml', cfg, tmp_path)
    teacher = LeftPickTeacher(scene, cfg, tmp_path)
    teacher.run()
    result = teacher.save(True)
    assert len(result['checks']) == 9 and all(c['passed'] for c in result['checks'])
    assert result['human_accepted'] is False and result['dataset_eligible'] is False
    assert result['right_hand_participates'] is False
    assert result['max_penetration_m'] < .002 and not result['numeric_warnings']
    grip = next(c for c in result['checks'] if c['name'] == 'left_five_finger_grip')
    assert np.min(grip['left_forces_N'][1:]) > .15
    assert grip['contact_positions_bottle_m']['index'][2] > grip['contact_positions_bottle_m']['pinky'][2]
    assert grip['thumb_four_finger_opposition_cosine'] < -.5
    move = next(c for c in result['checks'] if c['name'] == 'robot_rightward_motion')
    assert move['displacement_world_m'][1] == pytest.approx(-.05, abs=.012)
    assert teacher.bottle_axis[2] > .98
    assert np.asarray(scene.contacts()['hand_normal_force_N']).sum() == 0


def test_four_fingers_cannot_be_accepted_as_five(tmp_path, cfg):
    partial = deepcopy(cfg)
    partial['grasp']['closed'][-1] = 0.0
    scene = prepare(ROOT/'configs/scene.yaml', partial, tmp_path)
    teacher = LeftPickTeacher(scene, partial, tmp_path)
    with pytest.raises(StageFailure, match='left_five_finger_grip'):
        teacher.run()
    result = teacher.save(False, 'Negative control: little finger intentionally left open')
    assert result['physics_passed'] is False
    assert result['checks'][-1]['left_forces_N'][-1] < .15
    assert (tmp_path/'trajectory.npz').is_file()
