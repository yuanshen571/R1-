"""Integration checks for assembly, gravity, independent actions and coupled fingers."""
import mujoco
import numpy as np
import pytest

from r1_handover.runtime import Scene
from r1_handover.scene import ROOT, build


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    if not (ROOT/'vendor/verified_sources.json').exists():
        pytest.fail('Run scripts/fetch_models.py before integration checks')
    path, _ = build(output_dir=tmp_path_factory.mktemp('scene'))
    return Scene(path)


def test_real_joint_counts_and_free_bottle(scene):
    m = scene.model
    assert m.nu == 22
    assert m.neq == 10  # five URDF mimic equalities per hand, no object attachment
    frees = np.where(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    assert len(frees) == 1
    assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, frees[0]) == 'bottle_free'
    for name in ['left_wrist_pitch_joint','right_wrist_yaw_joint','floating_base_joint','waist_yaw_joint']:
        assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name) == -1


def test_bottle_settles_on_table_and_contact_is_not_fabricated(scene):
    scene.reset()
    start = scene.data.xpos[scene.bottle_body].copy()
    assert not scene.penetration_report()
    scene.step(3)
    config = scene.metadata['config']
    expected_z = config['table']['top_z'] + config['bottle']['height']/2
    assert abs(scene.data.xpos[scene.bottle_body,2]-expected_z) < 0.005
    assert np.linalg.norm(scene.data.xpos[scene.bottle_body,:2]-start[:2]) < 0.005
    contact = scene.contacts()
    assert np.asarray(contact['hand_normal_force_N']).sum() == 0
    assert contact['bottle_total_normal_force_N'] == pytest.approx(config['bottle']['mass']*9.81,rel=0.08)
    assert not scene.penetration_report()


def test_finger_couplings_and_action_ranges(scene):
    scene.reset()
    action = scene.get_action()
    for fraction in np.linspace(0,0.2,10):
        action[10:] = fraction
        scene.set_action(action)
        scene.step(0.1)
    assert scene.mimic_error() < 0.03
    assert np.isfinite(scene.data.qpos).all()
    assert not any(w.number for w in scene.data.warning)
    action[10] = 1.1
    with pytest.raises(ValueError,match='outside range'):
        scene.set_action(action)
