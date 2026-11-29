"""Task 009 admission: black table, head-only compile, 302-token single-view policy."""
from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest
import torch
import yaml

from r1_handover.act_data import VALID_CAMERA_LISTS
from r1_handover.act_model import ACT
from r1_handover.collect import source_hashes, validate_config
from r1_handover.pipeline_checks import (
    TASK7_HOME, TASK7_PROFILE, TASK8_PROFILE, TASK8_TABLE_RGBA, TASK9_PROFILE,
    check_profile, check_training_profile, read_preflight,
)
from r1_handover.scene import ROOT, build, enabled_cameras


def config(name, task='task9'):
    return yaml.safe_load((ROOT/f'configs/{task}_{name}.yaml').read_text())


def test_task9_configs_are_head_only_black_table_with_new_seeds():
    scene, task8_scene = config('scene'), config('scene', 'task8')
    assert enabled_cameras(scene) == ['head']
    assert list(config('collect')['cameras']) == ['head']
    assert 'wrist_mounts' not in scene['cameras']
    assert scene['table']['rgba'] == TASK8_TABLE_RGBA
    assert task8_scene['cameras']['enabled'] if 'enabled' in task8_scene['cameras'] else True
    motion = config('motion')
    assert motion['task_id'].startswith('009_')
    assert motion['video']['observation_cameras'] == ['head_preview']
    assert motion['scene']['fixed_left_home'] == TASK7_HOME
    for key in set(motion)-{'task_id', 'video'}:
        assert motion[key] == config('motion', 'task8')[key], key
    collect = config('collect')
    assert collect['count'] == 100 and collect['splits'] == [100, 0, 0]
    assert collect['seed'] == 20261129 and collect['sampling_region'] == 'disk'
    assert collect['task_profile'] == TASK9_PROFILE
    assert collect['preflight_record_video'] is True
    validate_config(collect)
    act = config('act')
    assert act['cameras'] == ['head']
    assert act['seed'] == 20261129 and act['rollout']['seed'] == 20261130
    assert act['expected_task_profile'] == TASK9_PROFILE
    check_profile(motion, scene, TASK9_PROFILE)


def test_task9_rejects_wrist_camera_or_wrong_camera_lists():
    task, scene = config('motion'), config('scene')
    with_left = deepcopy(scene)
    with_left['cameras']['enabled'] = ['head', 'left_wrist']
    with_left['cameras']['wrist_mounts'] = {'left': {'pos': [.03, -.012, -.012],
                                                     'xyaxes': [1, 0, 0, 0, -1, 0]}}
    with pytest.raises(ValueError, match='head preview only'):
        check_profile(task, with_left, TASK9_PROFILE)
    other = deepcopy(scene)
    other['cameras']['enabled'] = ['head', 'right_wrist']
    with pytest.raises(ValueError, match='head preview only'):
        check_profile(task, other, TASK9_PROFILE)
    check_profile(config('motion', 'task7'), config('scene', 'task7'), TASK7_PROFILE)
    check_profile(config('motion', 'task8'), config('scene', 'task8'), TASK8_PROFILE)
    task8_as_9 = deepcopy(config('scene', 'task7'))
    with pytest.raises(ValueError, match='head preview only'):
        check_profile(config('motion', 'task8'), task8_as_9, TASK9_PROFILE)


def test_task9_training_is_single_view_and_rejects_two_views():
    cfg = config('act')
    index = dict(task_profile=TASK9_PROFILE, simulation_task_config=config('motion'),
                 simulation_scene_config=config('scene'), sampling_region='disk', position_radius_m=.02)
    check_training_profile(index, cfg)
    with pytest.raises(ValueError, match=r"\['head'\]"):
        check_training_profile(index, {**cfg, 'cameras': ['head', 'left_wrist']})
    with pytest.raises(ValueError, match='profile mismatch'):
        check_training_profile({**index, 'task_profile': TASK8_PROFILE}, cfg)


def test_task9_preflight_receipt_is_profile_bound(tmp_path):
    cfg = config('collect')
    report = dict(task_profile=TASK9_PROFILE, passed=True, source_hashes=source_hashes(),
                  sampling_region='disk', position_radius_m=.02, position_range_m=[.02, .02],
                  probes=[dict(physics_passed=True, data_validated=True, videos_completed=True) for _ in range(9)])
    path = tmp_path/'preflight.json'
    path.write_text(json.dumps(report))
    read_preflight(path, cfg)
    with pytest.raises(ValueError, match='preflight'):
        read_preflight(path, {**cfg, 'task_profile': TASK8_PROFILE})


@pytest.fixture(scope='module')
def compiled_task9(tmp_path_factory):
    if not (ROOT/'vendor/verified_sources.json').exists():
        pytest.fail('Run scripts/fetch_models.py before integration checks')
    path, metadata = build(ROOT/'configs/task9_scene.yaml', tmp_path_factory.mktemp('task9'))
    model = mujoco.MjModel.from_xml_path(str(path))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'table_top')
    return {'path': path, 'model': model, 'cameras': names, 'metadata': metadata,
            'rgba': [float(v) for v in model.geom_rgba[gid]]}


def test_compiled_task9_has_head_only_and_black_table(compiled_task9):
    assert compiled_task9['cameras'] == ['head_preview']
    assert mujoco.mj_name2id(compiled_task9['model'], mujoco.mjtObj.mjOBJ_CAMERA,
                             'left_wrist_preview') == -1
    np.testing.assert_allclose(compiled_task9['rgba'], TASK8_TABLE_RGBA, atol=1e-6)
    assert 'left_wrist_preview' not in compiled_task9['path'].read_text()


def test_task9_source_tokens_are_302_and_two_view_stays_602():
    one = dict(config('act'))
    model = ACT(one, pretrained=False)
    with torch.no_grad():
        pred, mu, logvar = model(torch.zeros(1, 11), torch.zeros(1, 1, 3, 480, 640))
    assert model.last_source_shape == (1, 302, 512) and tuple(pred.shape) == (1, 100, 11)
    with pytest.raises(ValueError, match='RGB images'):
        model(torch.zeros(1, 11), torch.zeros(1, 2, 3, 480, 640))
    two = dict(config('act', 'task8'))
    dual = ACT(two, pretrained=False)
    with torch.no_grad():
        pred, _, _ = dual(torch.zeros(1, 11), torch.zeros(1, 2, 3, 480, 640))
    assert dual.last_source_shape == (1, 602, 512) and tuple(pred.shape) == (1, 100, 11)
    assert ['head'] in VALID_CAMERA_LISTS and ['head', 'left_wrist'] in VALID_CAMERA_LISTS


def test_task9_module_is_runnable():
    source = (ROOT/'src/r1_handover/task9.py').read_text()
    assert "if __name__ ==" in source and "main()" in source
