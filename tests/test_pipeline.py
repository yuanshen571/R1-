"""New-data authorization, task identity and all-training split boundaries."""
from copy import deepcopy
import csv
import hashlib
import json

import h5py
import numpy as np
import pytest
import yaml

from r1_handover.collect import source_hashes, update_index, validate_config
from r1_handover.pipeline_checks import (
    AUTHORIZATION, PROFILE, check_profile, check_training_profile, read_preflight,
)
from r1_handover.scene import ROOT


def profiles():
    task = yaml.safe_load((ROOT/'configs/task2_left_five_finger.yaml').read_text())
    scene = yaml.safe_load((ROOT/'configs/scene.yaml').read_text())
    return task, scene


@pytest.mark.parametrize('bad', ['direction', 'head', 'wrist', 'distance'])
def test_old_task_or_camera_cannot_enter_new_pipeline(bad):
    task, scene = profiles()
    check_profile(task, scene)
    if bad == 'direction': task['motion']['lateral_direction'] = 'right'
    if bad == 'head': scene['cameras']['head_pitch_down_deg'] = 30
    if bad == 'wrist': scene['cameras']['wrist_mounts']['left']['xyaxes'] = [0, 0, -1, 0, 1, 0]
    if bad == 'distance': scene['bottle']['edge_distance'] = .15
    with pytest.raises(ValueError): check_profile(task, scene)


def test_all_100_really_have_training_split(tmp_path):
    cfg = yaml.safe_load((ROOT/'configs/task5_collect.yaml').read_text())
    validate_config(cfg)
    manifest = {'config': cfg, 'episodes': [
        {'episode_id': f'episode_{i:04d}', 'path': f'episodes/episode_{i:04d}'} for i in range(100)]}
    update_index(tmp_path, manifest)
    splits = json.loads((tmp_path/'splits.json').read_text())['episodes']
    assert len(splits['train']) == 100 and splits['validation'] == splits['test'] == []
    assert all(r['split'] == 'train' for r in csv.DictReader((tmp_path/'review.csv').open()))
    assert all(r['decision'] == 'pending' for r in csv.DictReader((tmp_path/'review.csv').open()))


def test_new_index_requires_new_training_profile_and_horizon():
    task, scene = profiles()
    scene['bottle']['y'] = 0.  # Index stores the resolved common-home reference scene.
    index = {'task_profile': PROFILE, 'simulation_task_config': task, 'simulation_scene_config': scene,
             'sampling_region': 'disk', 'position_radius_m': .02}
    cfg = yaml.safe_load((ROOT/'configs/task5_act.yaml').read_text())
    check_training_profile(index, cfg)
    with pytest.raises(ValueError): check_training_profile({}, cfg)
    with pytest.raises(ValueError): check_training_profile(index, {})
    with pytest.raises(ValueError): check_training_profile({**index, 'sampling_region': 'rectangle'}, cfg)
    cfg['rollout']['duration_s'] = 18.2
    with pytest.raises(ValueError): check_training_profile(index, cfg)


@pytest.mark.parametrize('key,value', [('chunk_size', 50), ('batch_size', 4), ('learning_rate', 1e-4),
                                     ('loss_reduction', 'valid_elements'), ('gradient_clip_norm', 1.)])
def test_paper_profile_refuses_silent_algorithm_changes(key, value):
    task, scene = profiles(); scene['bottle']['y'] = 0.
    index = {'task_profile': PROFILE, 'simulation_task_config': task, 'simulation_scene_config': scene,
             'sampling_region': 'disk', 'position_radius_m': .02}
    cfg = yaml.safe_load((ROOT/'configs/task5_act.yaml').read_text())
    cfg[key] = value
    with pytest.raises(ValueError, match='Paper-aligned'): check_training_profile(index, cfg)


def test_paper_profile_requires_every_step_ensemble():
    task, scene = profiles(); scene['bottle']['y'] = 0.
    index = {'task_profile': PROFILE, 'simulation_task_config': task, 'simulation_scene_config': scene,
             'sampling_region': 'disk', 'position_radius_m': .02}
    cfg = yaml.safe_load((ROOT/'configs/task5_act.yaml').read_text())
    cfg['rollout']['query_every'] = 2
    with pytest.raises(ValueError, match='Paper inference'): check_training_profile(index, cfg)


def preflight_fixture(path, cfg):
    # Synthetic receipt exercises admission logic, NOT physics validation.
    report = {'task_profile': cfg['task_profile'], 'passed': True, 'source_hashes': source_hashes(),
              'sampling_region': cfg.get('sampling_region', 'rectangle'), 'position_radius_m': cfg.get('position_radius_m'),
              'position_range_m': cfg['position_range_m'], 'probes': [{'physics_passed': True}]*9}
    if cfg.get('preflight_record_video'):
        report['probes'] = [dict(physics_passed=True, data_validated=True, videos_completed=True) for _ in range(9)]
    path.write_text(json.dumps(report))
    return report


def test_preflight_failure_range_and_changed_source_are_rejected(tmp_path):
    cfg = yaml.safe_load((ROOT/'configs/task5_collect.yaml').read_text())
    p = tmp_path/'preflight.json'; report = preflight_fixture(p, cfg)
    read_preflight(p, cfg)
    for change in [dict(passed=False), dict(position_range_m=[.003, .005]), dict(source_hashes={}),
                   dict(sampling_region='rectangle', position_radius_m=None),
                   dict(probes=[{'physics_passed': True}]*8+[{'physics_passed': False}])]:
        p.write_text(json.dumps({**report, **change}))
        with pytest.raises(ValueError): read_preflight(p, cfg)


@pytest.mark.parametrize('task7', [False, True])
def test_pipeline_authorization_is_not_misreported_as_human_review(tmp_path, monkeypatch, task7):
    from r1_handover import act_data, collect
    from r1_handover.pipeline_checks import AUTHORIZATIONS
    cfg = yaml.safe_load((ROOT/f'configs/task{7 if task7 else 5}_collect.yaml').read_text()); cfg['count'] = 1
    batch = tmp_path/'batch'; ep = batch/'episodes/episode_0000'; ep.mkdir(parents=True)
    ref = batch/'reference'; ref.mkdir()
    if task7:
        task = yaml.safe_load((ROOT/'configs/task7_motion.yaml').read_text())
        scene = yaml.safe_load((ROOT/'configs/task7_scene.yaml').read_text())
    else:
        task, scene = profiles()
    scene['bottle']['y'] = 0.
    (ref/'resolved_scene.yaml').write_text(yaml.safe_dump(scene))
    (ep/'resolved_scene.yaml').write_text(yaml.safe_dump(scene))
    (ep/'task_config.yaml').write_text(yaml.safe_dump(task))
    checks = [{'name': 'robot_leftward_motion', 'passed': True}]+[
        {'name': f'synthetic_gate_{i}', 'passed': True} for i in range(8)]
    (ep/'result.json').write_text(json.dumps(dict(physics_passed=True, data_validated=True,
        videos_completed=True, checks=checks, carry_direction='robot_left', max_penetration_m=.001,
        max_mimic_error_rad=.001, numeric_warnings=[0]*8)))
    with h5py.File(ep/'episode.hdf5', 'w') as f:
        f.create_dataset('observations/qpos', data=np.zeros((3, 11)))
        for key in ['channel_names', 'arm_action_limits_rad', 'action_units', 'qpos_units']: f.attrs[key] = key
    p = tmp_path/'preflight.json'; preflight_fixture(p, cfg)
    receipt = {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    manifest = {'config': cfg, 'source_hashes': source_hashes(), 'preflight': receipt,
                'episodes': [{'episode_id': 'episode_0000', 'path': 'episodes/episode_0000', 'offset_xy_m': [0., 0.]}]}
    (batch/'manifest.json').write_text(json.dumps(manifest))
    (batch/'review.csv').write_text('episode_id,decision\nepisode_0000,pending\n')
    monkeypatch.setattr(act_data, 'validate_episode', lambda *a, **k: {'state_action_samples': 3})
    monkeypatch.setattr(collect, 'validate_videos', lambda p: {})
    before = act_data.digest(ep/'episode.hdf5')
    index = act_data.approve_batch(batch, tmp_path/'approval', local_check=True, authorized_pipeline=True)
    assert index['approval_kind'] == AUTHORIZATIONS[cfg['task_profile']] and index['user_authorized_training']
    assert not index['human_accepted'] and not index['human_review_completed']
    assert not index['episodes'][0]['human_accepted']
    assert act_data.read_index(tmp_path/'approval/training_index.json')['task_profile'] == cfg['task_profile']
    assert before == act_data.digest(ep/'episode.hdf5')
    assert (batch/'review.csv').read_text().endswith('pending\n')
    task['motion']['lateral_direction'] = 'right'
    (ep/'task_config.yaml').write_text(yaml.safe_dump(task))
    with pytest.raises(ValueError):
        act_data.approve_batch(batch, tmp_path/'wrong_approval', local_check=True, authorized_pipeline=True)
    assert not (tmp_path/'wrong_approval').exists()


def test_disk_boundary_and_uniform_area_sampling():
    from r1_handover.collect import position_for_attempt
    from r1_handover.sampling import in_region
    cfg = yaml.safe_load((ROOT/'configs/task5_collect.yaml').read_text())
    assert cfg['sampling_region'] == 'disk' and cfg['position_radius_m'] == .02
    points = np.array([position_for_attempt(i, cfg['seed'], cfg['position_range_m'],
                       cfg['sampling_region'], cfg['position_radius_m']) for i in range(4096)])
    assert np.array_equal(points[0], [0., 0.])
    assert np.allclose(np.linalg.norm(points[1:9], axis=1), .02)
    assert len(np.unique(points[:9], axis=0)) == 9
    assert np.all(np.linalg.norm(points, axis=1) <= .02+1e-12)
    assert .22 < np.mean(np.linalg.norm(points[9:], axis=1) < .01) < .28
    assert all(in_region(p, cfg) for p in points)
    assert not in_region([.02, .02], cfg)  # Square corner is outside this circle.
    replay = position_for_attempt(100, cfg['seed'], cfg['position_range_m'], 'disk', .02)
    assert np.array_equal(replay, points[100])


def test_rollout_new_position_stays_in_same_disk():
    pytest.importorskip('torch')
    from r1_handover.act_rollout import select_offset
    cfg = yaml.safe_load((ROOT/'configs/task5_collect.yaml').read_text())
    index = {**cfg, 'episodes': [{'offset_xy_m': [0., 0.]}]}
    for seed in range(100):
        offset = select_offset(index, seed)
        assert 1e-6 < np.linalg.norm(offset) <= .02
