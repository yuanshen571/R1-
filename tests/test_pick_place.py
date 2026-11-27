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

    # Policy and teacher must use precisely the same bounded feedforward adapter.
    action = scene.get_action()
    scene.set_action(action)
    expected = scene.data.ctrl.copy()
    for k, aid in enumerate(scene.actuator_ids[:10]):
        dof = scene.model.jnt_dofadr[scene.joint_ids[k]]
        expected[aid] = np.clip(expected[aid]+scene.data.qfrc_bias[dof]/scene.model.actuator_gainprm[aid, 0],
                                *scene.model.actuator_ctrlrange[aid])
    scene.set_compensated_action(action)
    assert np.array_equal(scene.data.ctrl, expected)


@pytest.mark.parametrize('direction', ['left', 'right'])
def test_left_five_finger_pick_move_and_place(tmp_path, cfg, direction):
    cfg = deepcopy(cfg)
    if direction == 'right':
        # Previously saved task configs must still mean robot-right.
        cfg['motion']['carry_hand_y_axis'] = [0., -.15, -1.]
        cfg['motion'].pop('support_dwell_s')
        cfg['motion'].pop('lateral_direction')
        cfg['motion']['rightward_distance'] = cfg['motion'].pop('lateral_distance')
        cfg['validation']['rightward_tolerance_m'] = cfg['validation'].pop('lateral_tolerance_m')
    scene = prepare(ROOT/'configs/scene.yaml', cfg, tmp_path)
    teacher = LeftPickTeacher(scene, cfg, tmp_path)
    teacher.run()
    result = teacher.save(True)
    assert len(result['checks']) == 9 and all(c['passed'] for c in result['checks'])
    assert result['human_accepted'] is False and result['dataset_eligible'] is False
    assert result['right_hand_participates'] is False
    assert set(np.load(tmp_path/'trajectory.npz').files) == {'time', 'stage', 'qpos', 'qvel', 'action', 'ctrl'}
    assert not (tmp_path/'contacts.jsonl').exists()
    assert result['max_penetration_m'] < .002 and not result['numeric_warnings']
    grip = next(c for c in result['checks'] if c['name'] == 'left_five_finger_grip')
    assert np.min(grip['left_forces_N'][1:]) > .15
    assert grip['contact_positions_bottle_m']['index'][2] > grip['contact_positions_bottle_m']['pinky'][2]
    assert grip['thumb_four_finger_opposition_cosine'] < -.5
    move = next(c for c in result['checks'] if c['name'] == f'robot_{direction}ward_motion')
    assert move['displacement_world_m'][1] == pytest.approx(.05 if direction == 'left' else -.05, abs=.012)
    assert result['carry_direction'] == f'robot_{direction}'
    assert teacher.bottle_axis[2] > .98
    assert np.asarray(scene.contacts()['hand_normal_force_N']).sum() == 0
    # New phase-independent evaluator must accept a known valid physical run.
    # Replay is ONLY a scoring test, never used by the autonomous controller.
    import mujoco
    from r1_handover.act_evaluation import Evaluator
    first = teacher.rows[0]
    scene.data.qpos[:], scene.data.qvel[:], scene.data.ctrl[:], scene.data.time = first['qpos'], first['qvel'], first['ctrl'], first['time']
    mujoco.mj_forward(scene.model, scene.data)
    evaluation = Evaluator(scene, cfg)
    opposite = deepcopy(cfg)
    opposite['motion'].pop('rightward_distance', None)
    opposite['motion'].update(lateral_direction='right' if direction == 'left' else 'left', lateral_distance=.05)
    opposite['validation']['lateral_tolerance_m'] = .012
    wrong_direction = Evaluator(scene, opposite)
    for row in teacher.rows[1:]:
        scene.data.qpos[:], scene.data.qvel[:], scene.data.ctrl[:], scene.data.time = row['qpos'], row['qvel'], row['ctrl'], row['time']
        mujoco.mj_forward(scene.model, scene.data)
        evaluation.observe(row['action'], cfg['control_dt'])
        wrong_direction.observe(row['action'], cfg['control_dt'])
    scored = evaluation.summary(teacher.rows[-1]['time'])
    assert scored['task_success'], scored
    rejected = wrong_direction.summary(teacher.rows[-1]['time'])
    assert not rejected['task_success']
    assert not next(c for c in rejected['checks'] if c['name'] == wrong_direction.carry_event)['passed']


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
