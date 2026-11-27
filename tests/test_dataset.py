"""Training-pair alignment, sparse frames, no tactile leakage and interruption handling."""
import csv
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from r1_handover.collect import VisionTeacher, recover_interrupted, update_index, validate_config
from r1_handover.dataset import LEFT, export_episode, load_sample, validate_episode
from r1_handover.pick_place import prepare
from r1_handover.scene import ROOT


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp('vision_episode')
    cfg = yaml.safe_load((ROOT/'configs/task3_vision.yaml').read_text())
    task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
    scene = prepare(ROOT/cfg['scene_config'], task, out)
    teacher = VisionTeacher(scene, task, out)
    for target in [.05, .10, .15]:
        teacher.action[10] = target
        teacher.tick()
    before = scene.data.qpos.copy()
    export_episode(scene, teacher, out, cfg, 'episode_test')
    assert np.array_equal(scene.data.qpos, before)
    teacher.save(False, 'Short integration fixture; not a completed demonstration')
    return out, teacher, scene


def test_pre_action_observation_matches_new_command(exported):
    out, teacher, scene = exported
    with h5py.File(out/'episode.hdf5') as f:
        assert f['action'][:, 5].tolist() == pytest.approx([.05, .10, .15])
        assert f['time'][:].tolist() == pytest.approx([0, .02, .04])
        qa = [scene.model.jnt_qposadr[scene.joint_ids[i]] for i in LEFT]
        assert np.allclose(f['observations/qpos'][0], teacher.rows[0]['qpos'][qa])
        assert f['observations/qpos'][0, 5] == pytest.approx(0.)
        assert not f.attrs['human_accepted'] and not f.attrs['dataset_eligible']
    trace = np.load(out/'trajectory.npz', allow_pickle=False)
    assert set(trace.files) == {'time', 'stage', 'qpos', 'qvel', 'action', 'ctrl'}
    assert not (out/'contacts.jsonl').exists()


def test_causal_image_hold_and_chunk_padding(exported):
    out, _, _ = exported
    with h5py.File(out/'episode.hdf5') as f:
        assert f['observations/image_frame_index'][:].tolist() == [0, 0, 1]
        assert f['observations/image_time'][:].tolist() == pytest.approx([0, .04])
    first = load_sample(out/'episode.hdf5', 0, 8)
    between = load_sample(out/'episode.hdf5', 1, 8)
    assert np.array_equal(first['images'], between['images'])
    assert between['is_pad'].tolist() == [False, False]+[True]*6
    assert validate_episode(out/'episode.hdf5')['valid']


def test_future_image_is_rejected(exported, tmp_path):
    import shutil
    path = tmp_path/'invalid.hdf5'
    shutil.copy2(exported[0]/'episode.hdf5', path)
    with h5py.File(path, 'r+') as f:
        f['observations/image_frame_index'][1] = 1  # t=.02 paired with future t=.04 image
    with pytest.raises(AssertionError):
        validate_episode(path)


def test_interrupted_attempt_is_retained_and_not_counted(tmp_path):
    path = tmp_path/'attempts/attempt_0000'
    path.mkdir(parents=True)
    (path/'episode.partial.hdf5').write_bytes(b'interrupted')
    manifest = {'episodes': [], 'attempts': [{'status': 'running', 'episode_id': 'episode_0000',
                 'path': 'attempts/attempt_0000', 'offset_xy_m': [0, 0]}]}
    recover_interrupted(tmp_path, manifest)
    assert manifest['attempts'][0]['status'] == 'interrupted'
    assert not manifest['episodes']
    assert (path/'episode.partial.hdf5').read_bytes() == b'interrupted'


@pytest.mark.parametrize('already_moved', [False, True])
def test_completed_attempt_recovery_is_idempotent(exported, tmp_path, monkeypatch, already_moved):
    import json
    import shutil
    from r1_handover import collect
    original = tmp_path/'attempts/attempt_0000'
    dest = tmp_path/'episodes/episode_0000'
    path = dest if already_moved else original
    path.mkdir(parents=True)
    shutil.copy2(exported[0]/'episode.hdf5', path/'episode.hdf5')
    (path/'result.json').write_text(json.dumps({'physics_passed': True, 'data_validated': True, 'videos_completed': True}))
    (path/'video_manifest.json').write_text(json.dumps({'completed': True, 'files': ['test.mp4']}))
    (path/'test.mp4').write_bytes(b'video decoder is independently exercised by CLI pilots')
    monkeypatch.setattr(collect, 'validate_videos', lambda p: {})
    manifest = {'episodes': [], 'attempts': [{'status': 'running', 'episode_id': 'episode_0000',
                 'path': str(original.relative_to(tmp_path)), 'offset_xy_m': [0, 0]}]}
    recover_interrupted(tmp_path, manifest)
    recover_interrupted(tmp_path, manifest)
    assert len(manifest['episodes']) == 1 and dest.is_dir()
    assert manifest['attempts'][0]['status'] == 'validated'


def test_episode_split_and_review_survive_resume(tmp_path):
    manifest = {'config': {'count': 100, 'seed': 7},
                'episodes': [{'episode_id': f'episode_{i:04d}', 'path': f'episodes/episode_{i:04d}'} for i in range(100)]}
    update_index(tmp_path, manifest)
    groups = {k: {e['episode_id'] for e in manifest['episodes'] if e['split'] == k}
              for k in ['train', 'validation', 'test']}
    assert [len(groups[k]) for k in groups] == [80, 10, 10]
    assert not (groups['train'] & groups['test'] or groups['train'] & groups['validation'] or groups['test'] & groups['validation'])
    rows = list(csv.DictReader((tmp_path/'review.csv').open()))
    rows[0]['decision'] = 'reject'; rows[0]['notes'] = 'User review retained'
    with (tmp_path/'review.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    update_index(tmp_path, manifest)
    saved = list(csv.DictReader((tmp_path/'review.csv').open()))
    assert saved[0]['decision'] == 'reject' and saved[0]['notes'] == 'User review retained'


def test_invalid_collection_count_and_rate_are_rejected():
    cfg = yaml.safe_load((ROOT/'configs/task3_vision.yaml').read_text())
    validate_config(cfg)
    cfg['count'] = -1
    with pytest.raises(ValueError):
        validate_config(cfg)
    cfg['count'] = 100; cfg['image_fps'] = 50
    with pytest.raises(ValueError):
        validate_config(cfg)
