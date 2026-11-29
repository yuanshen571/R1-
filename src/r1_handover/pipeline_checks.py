"""Versioned task profiles and nine-position physical preflight. No robot access."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .scene import ROOT
from .task_motion import lateral_motion
from .sampling import in_region

PROFILE = 'leftward_12cm_forward_wrist_v1'
AUTHORIZATION = 'user_authorized_new_leftward_collection_and_training'
TASK7_PROFILE = 'leftward_12cm_left_mount_rx_minus90_v2'
TASK8_PROFILE = 'leftward_12cm_left_mount_rx_minus90_black_table_v1'
TASK9_PROFILE = 'leftward_12cm_left_mount_rx_minus90_black_table_head_only_v1'
ALIGNED_MOUNT_PROFILES = (TASK7_PROFILE, TASK8_PROFILE, TASK9_PROFILE)
AUTHORIZATIONS = {
    PROFILE: AUTHORIZATION,
    TASK7_PROFILE: 'user_authorized_task007_new_mount_collection_and_training',
    TASK8_PROFILE: 'user_authorized_task008_black_table_collection_and_training',
    TASK9_PROFILE: 'user_authorized_task009_head_only_black_table_collection_and_training',
}
TASK7_HOME = [0.07024459990097016, -0.13690956247487104, 0.3096396694507102,
              -0.10670696119567832, -1.4621298005810768]
DEFAULT_TABLE_RGBA = [0.42, 0.28, 0.17, 1.0]
TASK8_TABLE_RGBA = [0.03, 0.03, 0.03, 1.0]


def check_profile(task, scene, profile=PROFILE):
    if profile not in AUTHORIZATIONS:
        raise ValueError("Unknown collection task profile")
    direction, dy, _ = lateral_motion(task)
    if direction != 'left' or abs(dy-.05) > 1e-9:
        raise ValueError('Task 005 requires robot-left (+Y) 5 cm, not historical robot-right data')
    if task['motion'].get('support_dwell_s', 0.) < .3:
        raise ValueError('Task 005 requires sustained table support before release')
    if (scene['bottle']['x'] is not None or abs(scene['bottle']['edge_distance']-.12) > 1e-9
            or abs(task['scene']['bottle_y']) > 1e-9):
        raise ValueError('Reference bottle must be on midline, center 12 cm from near table edge')
    cameras = scene['cameras']
    if cameras.get('head_pitch_down_deg') != 55:
        raise ValueError('Task 005 requires the updated 55-degree head preview')
    enabled = list(cameras.get('enabled', ['head', 'left_wrist', 'right_wrist']))
    if 'head' not in enabled:
        raise ValueError('Every task profile requires the head preview camera')
    if profile == TASK9_PROFILE:
        if enabled != ['head']:
            raise ValueError('Task 009 compiles the head preview only and must not define wrist cameras')
        if 'left' in cameras.get('wrist_mounts', {}):
            raise ValueError('Task 009 removes the left wrist camera; no left wrist mount may remain')
    else:
        if 'left_wrist' not in enabled:
            raise ValueError('Only task 009 may drop the left wrist camera')
        wrist = cameras['wrist_mounts']['left']
        x, y = np.asarray(wrist['xyaxes'], dtype=float).reshape(2, 3)
        if (not np.allclose(wrist['pos'], [.03, -.012, -.012], atol=1e-10)
                or not np.allclose(-np.cross(x, y), [0., 0., 1.], atol=1e-10)):
            raise ValueError('Left wrist preview must use the corrected position and wrist-to-fingers optical axis')

    if profile in ALIGNED_MOUNT_PROFILES:
        from scipy.spatial.transform import Rotation
        label = {TASK7_PROFILE: 'Task 007', TASK8_PROFILE: 'Task 008', TASK9_PROFILE: 'Task 009'}[profile]
        mount = scene['hands']['left']
        expected_rotation = Rotation.from_euler('xyz', [-np.pi/2, 0., -np.pi/2]).as_matrix()
        if (not np.allclose(mount['pos'], [.075, 0., 0.], atol=1e-12, rtol=0)
                or not np.allclose(Rotation.from_euler('xyz', mount['rpy']).as_matrix(),
                                   expected_rotation, atol=1e-12, rtol=0)):
            raise ValueError(f'{label} requires the photo-aligned left fixed mount, not the old mount')
        for home in (task['scene'].get('fixed_left_home', []), scene['robot']['home_left']):
            if np.shape(home) != (5,) or not np.allclose(home, TASK7_HOME, atol=1e-12, rtol=0):
                raise ValueError(f'{label} requires the recorded common palm-up left home')
        if not np.array_equal(scene['hands']['home_left'], np.zeros(6)):
            raise ValueError(f'{label} starts with all six left-hand channels open')
        table_rgba = list(scene['table'].get('rgba', DEFAULT_TABLE_RGBA))
        if profile in (TASK8_PROFILE, TASK9_PROFILE):
            if not np.allclose(table_rgba, TASK8_TABLE_RGBA, atol=1e-12, rtol=0):
                raise ValueError(f'{label} requires the explicit black tabletop RGBA')
        elif not np.allclose(table_rgba, DEFAULT_TABLE_RGBA, atol=1e-12, rtol=0):
            raise ValueError('Task 007 keeps the historical brown tabletop; the black table belongs to tasks 008/009')


def check_training_profile(index, config):
    profile = config.get('expected_task_profile')
    if profile in ALIGNED_MOUNT_PROFILES:
        label = {TASK7_PROFILE: 'Task 007', TASK8_PROFILE: 'Task 008', TASK9_PROFILE: 'Task 009'}[profile]
        if config.get('model_revision') != 'act_paper_v2':
            raise ValueError(f'{label} requires the successful paper-aligned ACT model revision')
        expected_views = ['head'] if profile == TASK9_PROFILE else ['head', 'left_wrist']
        if config.get('cameras') != expected_views:
            raise ValueError(f'{label} requires exactly the policy views {expected_views}')
    if config.get('model_revision') == 'act_paper_v2':
        required = dict(chunk_size=100, batch_size=8, learning_rate=1e-5, backbone_learning_rate=1e-5,
                        hidden_dim=512, heads=8, encoder_layers=4, decoder_layers=7, feedforward_dim=3200,
                        latent_dim=32, dropout=.1, kl_weight=10., loss_reduction='all_elements',
                        statistics_ddof=1, gradient_clip_norm=None, sampling='episode_epoch', epochs=2000)
        if any(config.get(k) != v for k, v in required.items()):
            raise ValueError('Paper-aligned ACT parameters changed; use the declared paper-aligned profile')
        rollout = config['rollout']
        if (rollout.get('temporal_ensemble') is not True or rollout['query_every'] != 1
                or rollout['control_dt'] != .02 or rollout['temporal_ensemble_coefficient'] != .01
                or rollout.get('image_dt') != .04):
            raise ValueError('Paper inference requires temporal ensembling at every 50 Hz control step; existing RGB is 25 fps')
    actual, expected = index.get('task_profile'), config.get('expected_task_profile')
    if actual != expected and (actual is not None or expected is not None):
        raise ValueError('Training task profile mismatch: use the matching new data and ACT configuration')
    if expected in AUTHORIZATIONS:
        if config.get('expected_sampling_region') is not None and (
                index.get('sampling_region') != config['expected_sampling_region'] or
                index.get('position_radius_m') != config['expected_position_radius_m']):
            raise ValueError('Training sampling region/radius mismatch; use the newly collected disk dataset')
        task = deepcopy(index['simulation_task_config'])
        task['scene']['bottle_y'] = index['simulation_scene_config']['bottle']['y']
        check_profile(task, index['simulation_scene_config'], expected)
        if config['rollout']['duration_s'] < 22.:
            raise ValueError('New leftward rollout requires at least the prescribed 22-second horizon')


def read_preflight(path, cfg):
    from .collect import source_hashes
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    if (cfg.get('task_profile') not in AUTHORIZATIONS
            or report.get('task_profile') != cfg.get('task_profile') or not report.get('passed')
            or len(report.get('probes', [])) != 9 or not all(r['physics_passed'] for r in report['probes'])
            or report['position_range_m'] != cfg['position_range_m']
            or report.get('sampling_region', 'rectangle') != cfg.get('sampling_region', 'rectangle')
            or report.get('position_radius_m') != cfg.get('position_radius_m')
            or report['source_hashes'] != source_hashes()):
        raise ValueError('A successful, current nine-position preflight with matching range is required')
    if cfg.get('preflight_record_video') and not all(
            r.get('data_validated') and r.get('videos_completed') for r in report['probes']):
        raise ValueError('Task 007/008/009 preflight requires all nine data/video audits')
    return report, {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def preflight(config, output):
    from .collect import position_for_attempt, run_attempt, source_hashes, validate_config, write_json
    from .pick_place import prepare
    cfg = yaml.safe_load(Path(config).read_text())
    validate_config(cfg)
    if cfg.get('task_profile') not in AUTHORIZATIONS:
        raise ValueError('Use a supported dedicated collection configuration')
    task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
    scene_cfg = yaml.safe_load((ROOT/cfg['scene_config']).read_text())
    check_profile(task, scene_cfg, cfg['task_profile'])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference = output/'reference'; reference.mkdir()
    scene = prepare(ROOT/cfg['scene_config'], task, reference)
    home = scene.metadata['config']['robot']['home_left']
    report = {'task_profile': cfg['task_profile'], 'passed': False, 'position_range_m': cfg['position_range_m'],
              'sampling_region': cfg.get('sampling_region', 'rectangle'),
              'position_radius_m': cfg.get('position_radius_m'),
              'fixed_home_left': home, 'source_hashes': source_hashes(), 'probes': [],
              'kind': 'scripted physical preflight, not ACT or a success-rate estimate'}
    for i in range(9):
        offset = position_for_attempt(i, cfg['seed'], cfg['position_range_m'],
                                      cfg.get('sampling_region', 'rectangle'), cfg.get('position_radius_m'))
        result = run_attempt(output/f'probe_{i:02d}', cfg, task, scene_cfg, home,
                             offset, f'preflight_{i:02d}', export=cfg.get('preflight_record_video', False))
        result['path'] = str(output/f'probe_{i:02d}')
        result['offset_xy_m'] = offset.tolist()
        report['probes'].append(result)
        write_json(output/'preflight.json', report)
        print(f'Preflight {i+1}/9 offset={offset.tolist()} pass={result["physics_passed"]} {result["failure"] or ""}', flush=True)
    report['passed'] = all(r['physics_passed'] and (not cfg.get('preflight_record_video') or
        r.get('data_validated') and r.get('videos_completed')) for r in report['probes'])
    write_json(output/'preflight.json', report)
    print(f'Preflight report: {output}/preflight.json', flush=True)
    if not report['passed']:
        raise SystemExit(1)
    return output/'preflight.json'


def check_batch_profile(batch, manifest):
    """Verify every task/scene, not only the first episode used by rollout."""
    from .collect import source_hashes
    cfg = manifest['config']
    if cfg.get('task_profile') not in AUTHORIZATIONS or cfg['splits'] != [100, 0, 0]:
        raise ValueError('A fresh versioned all-training batch is required')
    if manifest['source_hashes'] != source_hashes():
        raise ValueError('New batch source/config differs from the current training version')
    report, receipt = read_preflight(manifest['preflight']['path'], cfg)
    if receipt != manifest['preflight']:
        raise ValueError('Preflight receipt changed after collection')
    reference = yaml.safe_load((batch/'reference/resolved_scene.yaml').read_text())
    first_task = yaml.safe_load((batch/manifest['episodes'][0]['path']/'task_config.yaml').read_text())
    profile_task = deepcopy(first_task)
    profile_task['scene']['bottle_y'] = reference['bottle']['y']
    check_profile(profile_task, reference, cfg['task_profile'])
    normalized_task = deepcopy(first_task); normalized_task['scene'].pop('bottle_y')
    for episode in manifest['episodes']:
        path = (batch/episode['path']).resolve()
        if not path.is_relative_to(batch):
            raise ValueError('Episode path escapes selected batch')
        task = yaml.safe_load((path/'task_config.yaml').read_text())
        resolved = yaml.safe_load((path/'resolved_scene.yaml').read_text())
        dx, dy = episode['offset_xy_m']
        if (not in_region([dx, dy], cfg)
                or abs(task['scene']['bottle_y']-dy) > 1e-10
                or abs(resolved['bottle']['y']-dy) > 1e-10
                or abs(resolved['bottle']['edge_distance']-(.12+dx)) > 1e-10):
            raise ValueError('Episode placement does not match the approved range and saved offset')
        task['scene'].pop('bottle_y')
        if task != normalized_task:
            raise ValueError('Mixed action directions or task configurations in new batch')
        for key in ['table', 'robot', 'hands', 'simulation', 'cameras']:
            if resolved[key] != reference[key]:
                raise ValueError(f'Mixed home/geometry/camera settings: {key}')
        bottle = deepcopy(resolved['bottle']); base_bottle = deepcopy(reference['bottle'])
        for key in ['x', 'y', 'edge_distance']:
            bottle.pop(key); base_bottle.pop(key)
        if bottle != base_bottle:
            raise ValueError('Bottle physical parameters changed within batch')
        result = json.loads((path/'result.json').read_text())
        names = {r['name'] for r in result['checks']}
        if (result.get('carry_direction') != 'robot_left'
                or 'robot_leftward_motion' not in names or 'robot_rightward_motion' in names):
            raise ValueError('New batch contains historical/rightward result')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/task5_collect.yaml')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    preflight(args.config, args.output)


if __name__ == '__main__':
    main()
