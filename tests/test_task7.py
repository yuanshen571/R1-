"""Admission boundaries for a new mount, fresh data and its final checkpoint."""
from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from r1_handover.collect import source_hashes, validate_config
from r1_handover.pipeline_checks import (
    AUTHORIZATIONS, PROFILE, TASK7_HOME, TASK7_PROFILE,
    check_profile, check_training_profile, read_preflight,
)
from r1_handover.scene import ROOT


def config(name):
    return yaml.safe_load((ROOT/f'configs/task7_{name}.yaml').read_text())


def test_old_mount_or_home_cannot_be_relabeled_as_task7():
    task, scene = config('motion'), config('scene')
    check_profile(task, scene, TASK7_PROFILE)
    assert scene['robot']['home_left'] == task['scene']['fixed_left_home'] == TASK7_HOME
    old_mount = deepcopy(scene)
    old_mount['hands']['left']['rpy'] = [0., np.pi/2, 0.]
    with pytest.raises(ValueError, match='fixed mount'):
        check_profile(task, old_mount, TASK7_PROFILE)
    wrong_home = deepcopy(task)
    wrong_home['scene']['fixed_left_home'][4] += np.pi/2
    with pytest.raises(ValueError, match='palm-up'):
        check_profile(wrong_home, scene, TASK7_PROFILE)


def test_new_training_rejects_old_data_and_preserves_successful_algorithm():
    cfg = config('act')
    previous = yaml.safe_load((ROOT/'configs/task5_act.yaml').read_text())
    for key in set(previous)-{'task_id', 'expected_task_profile'}:
        assert cfg[key] == previous[key], key
    index = dict(task_profile=TASK7_PROFILE, simulation_task_config=config('motion'),
                 simulation_scene_config=config('scene'), sampling_region='disk', position_radius_m=.02)
    check_training_profile(index, cfg)
    with pytest.raises(ValueError, match='profile mismatch'):
        check_training_profile({**index, 'task_profile': PROFILE}, cfg)
    with pytest.raises(ValueError, match='revision'):
        check_training_profile(index, {**cfg, 'model_revision': 'act_v1'})
    collection = config('collect')
    validate_config(collection)
    assert collection['count'] == 100 and collection['splits'] == [100, 0, 0]
    assert collection['scene_config'] == 'configs/task7_scene.yaml'
    assert collection['preflight_record_video'] is True


def test_task7_preflight_requires_its_own_nine_video_audits(tmp_path):
    cfg = config('collect')
    report = dict(task_profile=TASK7_PROFILE, passed=True, source_hashes=source_hashes(),
                  sampling_region='disk', position_radius_m=.02, position_range_m=[.02, .02],
                  probes=[dict(physics_passed=True, data_validated=True, videos_completed=True) for _ in range(9)])
    path = tmp_path/'preflight.json'
    path.write_text(json.dumps(report))
    read_preflight(path, cfg)
    report['probes'][8]['videos_completed'] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='video audits'):
        read_preflight(path, cfg)
    report['task_profile'] = PROFILE
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='preflight'):
        read_preflight(path, cfg)


def test_authorized_task7_index_does_not_claim_human_review(tmp_path):
    from r1_handover.act_data import read_index
    index = dict(format='r1_act_all_train_v1', task_profile=TASK7_PROFILE,
                 approval_kind=AUTHORIZATIONS[TASK7_PROFILE], user_authorized_training=True,
                 human_accepted=False, human_review_completed=False, usable_for_training=True,
                 cameras=['head', 'left_wrist'], split_policy='all_train_no_validation_no_test',
                 local_check=True, episodes=[dict(episode_id='synthetic', user_authorized_training=True)])
    path = tmp_path/'training_index.json'
    path.write_text(json.dumps(index))
    assert read_index(path, verify_hashes=False)['human_review_completed'] is False
    index['approval_kind'] = AUTHORIZATIONS[PROFILE]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='approved'):
        read_index(path, verify_hashes=False)


def test_task7_rollout_refuses_old_checkpoint_before_loading_network(tmp_path):
    torch = pytest.importorskip('torch')
    from r1_handover.act_rollout import run
    path = tmp_path/'old.pt'
    torch.save(dict(format='r1_act_checkpoint_v1', fingerprint=dict(config={
        'expected_task_profile': PROFILE})), path)
    output = tmp_path/'must_not_exist'
    with pytest.raises(ValueError, match='Checkpoint task profile mismatch'):
        run(path, output, device='cpu', expected_task_profile=TASK7_PROFILE)
    assert not output.exists()
