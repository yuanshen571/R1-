"""Task 008 admission: black table, unchanged mount/home, two-view policy only."""
from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest
import yaml

from r1_handover.collect import source_hashes, validate_config
from r1_handover.pipeline_checks import (
    AUTHORIZATIONS, DEFAULT_TABLE_RGBA, PROFILE, TASK7_HOME, TASK7_PROFILE,
    TASK8_PROFILE, TASK8_TABLE_RGBA, check_profile, check_training_profile, read_preflight,
)
from r1_handover.scene import ROOT, build


def config(name, task='task8'):
    return yaml.safe_load((ROOT/f'configs/{task}_{name}.yaml').read_text())


def test_task8_config_is_task7_plus_black_table_and_new_seeds():
    scene, old_scene = config('scene'), config('scene', 'task7')
    assert scene['table'].pop('rgba') == TASK8_TABLE_RGBA
    old_scene['table'].pop('rgba', None)
    scene['task']['name'] = old_scene['task']['name']
    assert scene == old_scene
    motion, old_motion = config('motion'), config('motion', 'task7')
    motion['task_id'] = old_motion['task_id']
    assert motion == old_motion
    collect, old_collect = config('collect'), config('collect', 'task7')
    assert collect['seed'] == 20261129 and collect['count'] == 100 and collect['splits'] == [100, 0, 0]
    assert collect['task_profile'] == TASK8_PROFILE
    assert collect['scene_config'] == 'configs/task8_scene.yaml'
    assert collect['task_config'] == 'configs/task8_motion.yaml'
    for key in set(old_collect)-{'task_id', 'seed', 'scene_config', 'task_config', 'task_profile'}:
        assert collect[key] == old_collect[key], key
    act, old_act = config('act'), config('act', 'task7')
    assert act['seed'] == 20261129 and act['rollout']['seed'] == 20261130
    assert act['expected_task_profile'] == TASK8_PROFILE
    assert act['cameras'] == ['head', 'left_wrist']
    for key in set(old_act)-{'task_id', 'seed', 'expected_task_profile', 'rollout'}:
        assert act[key] == old_act[key], key
    assert act['rollout'] == {**old_act['rollout'], 'seed': 20261130}
    validate_config(collect)


def test_black_table_is_admitted_only_for_task8():
    task8, scene8 = config('motion'), config('scene')
    check_profile(task8, scene8, TASK8_PROFILE)
    assert TASK8_PROFILE in AUTHORIZATIONS
    brown = deepcopy(scene8)
    brown['table']['rgba'] = DEFAULT_TABLE_RGBA
    with pytest.raises(ValueError, match='black tabletop'):
        check_profile(task8, brown, TASK8_PROFILE)
    check_profile(config('motion', 'task7'), config('scene', 'task7'), TASK7_PROFILE)
    black_for_task7 = deepcopy(config('scene', 'task7'))
    black_for_task7['table']['rgba'] = TASK8_TABLE_RGBA
    with pytest.raises(ValueError, match='brown tabletop'):
        check_profile(config('motion', 'task7'), black_for_task7, TASK7_PROFILE)


def test_task8_keeps_mount_home_and_cameras():
    task, scene = config('motion'), config('scene')
    assert scene['robot']['home_left'] == task['scene']['fixed_left_home'] == TASK7_HOME
    assert scene['cameras']['head_pitch_down_deg'] == 55
    assert np.allclose(scene['cameras']['wrist_mounts']['left']['pos'], [.03, -.012, -.012])
    changed = deepcopy(scene)
    changed['hands']['left']['rpy'] = [0., np.pi/2, 0.]
    with pytest.raises(ValueError, match='fixed mount'):
        check_profile(task, changed, TASK8_PROFILE)


def test_task8_training_requires_two_views_and_the_same_algorithm():
    cfg = config('act')
    index = dict(task_profile=TASK8_PROFILE, simulation_task_config=config('motion'),
                 simulation_scene_config=config('scene'), sampling_region='disk', position_radius_m=.02)
    check_training_profile(index, cfg)
    with pytest.raises(ValueError, match='policy views'):
        check_training_profile(index, {**cfg, 'cameras': ['head']})
    with pytest.raises(ValueError, match='revision'):
        check_training_profile(index, {**cfg, 'model_revision': 'act_v1'})
    with pytest.raises(ValueError, match='profile mismatch'):
        check_training_profile({**index, 'task_profile': TASK7_PROFILE}, cfg)


def test_task8_preflight_receipt_is_profile_bound(tmp_path):
    cfg = config('collect')
    report = dict(task_profile=TASK8_PROFILE, passed=True, source_hashes=source_hashes(),
                  sampling_region='disk', position_radius_m=.02, position_range_m=[.02, .02],
                  probes=[dict(physics_passed=True, data_validated=True, videos_completed=True) for _ in range(9)])
    path = tmp_path/'preflight.json'
    path.write_text(json.dumps(report))
    read_preflight(path, cfg)
    with pytest.raises(ValueError, match='preflight'):
        read_preflight(path, {**cfg, 'task_profile': PROFILE})


@pytest.fixture(scope='module')
def compiled_tables(tmp_path_factory):
    if not (ROOT/'vendor/verified_sources.json').exists():
        pytest.fail('Run scripts/fetch_models.py before integration checks')
    tables = {}
    for task in ['task7', 'task8']:
        path, _ = build(ROOT/f'configs/{task}_scene.yaml', tmp_path_factory.mktemp(task))
        model = mujoco.MjModel.from_xml_path(str(path))
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'table_top')
        tables[task] = [float(v) for v in model.geom_rgba[gid]]
    return tables


def test_compiled_scene_uses_configured_table_colour(compiled_tables):
    np.testing.assert_allclose(compiled_tables['task7'], DEFAULT_TABLE_RGBA, atol=1e-12)
    np.testing.assert_allclose(compiled_tables['task8'], TASK8_TABLE_RGBA, atol=1e-6)


def test_task8_module_is_runnable():
    source = (ROOT/'src/r1_handover/task8.py').read_text()
    assert "if __name__ ==" in source and "main()" in source
