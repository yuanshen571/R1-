"""Task 003: resumable vision-only simulation demonstrations. No hardware access."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np
from PIL import Image, ImageDraw
import yaml

from .dataset import export_episode, validate_episode
from .pick_place import LeftPickTeacher, prepare
from .recording import render_recording
from .scene import ROOT
from .sampling import sample_offset


def write_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def source_hashes():
    paths = sorted((ROOT/'src/r1_handover').glob('*.py'))+sorted((ROOT/'configs').glob('*'))
    paths += [ROOT/'pyproject.toml', ROOT/'uv.lock']
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def validate_videos(out):
    import imageio_ffmpeg
    manifest = json.loads((out/'video_manifest.json').read_text())
    expected = ['overview.mp4', 'grasp_closeup.mp4', 'observations.mp4']
    if not manifest['completed'] or manifest['files'] != expected:
        raise ValueError('Missing completed review videos')
    report = {}
    for name in expected:
        reader = imageio_ffmpeg.read_frames(str(out/name))
        try:
            metadata = next(reader)
            frames = sum(1 for _ in reader)
        finally:
            reader.close()
        if frames != manifest['frames'] or abs(metadata['fps']-manifest['fps']) > 1e-6:
            raise ValueError(f'Video frame count or FPS mismatch: {name}')
        report[name] = {'frames_decoded': frames, 'fps': metadata['fps'], 'size': metadata['size']}
    write_json(out/'video_decode_validation.json', report)
    return report


class VisionTeacher(LeftPickTeacher):
    def __init__(self, *args):
        self.commands = []
        super().__init__(*args)

    def tick(self):
        # Teacher.rows stores observations at boundaries. Capture the NEW
        # command before stepping, rather than mislabelling t with the command
        # that already produced the state at t.
        self.commands.append({'time': float(self.d.time), 'action': self.action.copy()})
        return super().tick()

    def save(self, passed, failure=None):
        # Contact arrays exist in RAM for physical gates only. No pressure,
        # force or contact time series is serialized for this vision-only task.
        keys = ['time', 'stage', 'qpos', 'qvel', 'action', 'ctrl']
        np.savez_compressed(self.out/'trajectory.npz', **{k: np.asarray([r[k] for r in self.rows]) for k in keys})
        result = {'task': self.cfg['task_id'], 'physics_passed': bool(passed),
                  'carry_direction': f'robot_{self.carry_direction}',
                  'requested_lateral_distance_m': abs(self.carry_dy),
                  'target_world_y_displacement_m': self.carry_dy,
                  'failure': failure, 'last_stage': self.stage,
                  'human_accepted': False, 'dataset_eligible': False,
                  'checks': [{k: row[k] for k in ['name', 'time', 'passed']} for row in self.checks],
                  'duration_s': float(self.d.time), 'max_penetration_m': self.max_penetration,
                  'max_mimic_error_rad': self.max_mimic_error,
                  'numeric_warnings': [int(w.number) for w in self.d.warning],
                  'saved_observations': 'RGB + left 11 joint positions; no tactile',
                  'audit_trace_note': 'Full simulation state for replay only; not a policy input',
                  'initial_bottle_on_midline': bool(abs(self.scene.metadata['bottle_initial_pos'][1]) < 1e-9)}
        write_json(self.out/'result.json', result)
        return result


def position_for_attempt(index, seed, ranges, region='rectangle', radius=None):
    grid = [(0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    if index < len(grid):
        if region == 'disk':
            vector = np.asarray(grid[index], dtype=float)
            return vector/np.linalg.norm(vector)*radius if np.any(vector) else np.zeros(2)
        return np.asarray(grid[index])*ranges
    return sample_offset(np.random.default_rng(np.random.SeedSequence([seed, index])), ranges, region, radius)


def run_attempt(out, cfg, task, scene_cfg, fixed_home, offset, episode_id, export=True):
    out.mkdir(parents=True, exist_ok=False)
    scene_cfg, task = deepcopy(scene_cfg), deepcopy(task)
    if scene_cfg['bottle']['x'] is None:
        scene_cfg['bottle']['edge_distance'] += float(offset[0])
    else:
        scene_cfg['bottle']['x'] += float(offset[0])
    task['scene']['bottle_y'] = float(offset[1])
    task['scene']['fixed_left_home'] = list(fixed_home)
    task['task_id'] = cfg['task_id']
    path = out/'input_scene.yaml'
    path.write_text(yaml.safe_dump(scene_cfg, sort_keys=False))
    (out/'task_config.yaml').write_text(yaml.safe_dump(task, sort_keys=False))
    write_json(out/'variation.json', {'offset_xy_m': offset.tolist(), 'fixed_home_left': fixed_home})
    teacher, scene, passed, failure = None, None, False, None
    try:
        with open(os.devnull, 'w') as log, redirect_stdout(log):
            scene = prepare(path, task, out)
            compiled = scene.metadata['config']['cameras'].get('enabled', ['head', 'left_wrist', 'right_wrist'])
            if list(cfg['cameras']) != list(compiled):
                raise ValueError(f'Collection cameras {list(cfg["cameras"])} do not match compiled {compiled}')
            teacher = VisionTeacher(scene, task, out)
            teacher.run()
            passed = True
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        (out/'failure.txt').write_text(traceback.format_exc())
    if teacher is not None:
        result = teacher.save(passed, failure)
    else:
        result = {'task': cfg['task_id'], 'physics_passed': False, 'failure': failure,
                  'human_accepted': False, 'dataset_eligible': False, 'last_stage': 'preparation'}
        write_json(out/'result.json', result)
    if not export:
        return {'physics_passed': passed, 'failure': failure, 'path': str(out)}
    data = None
    export_error = None
    if passed:
        try:
            data = export_episode(scene, teacher, out, cfg, episode_id)
        except Exception as exc:
            export_error = f'{type(exc).__name__}: {exc}'
            (out/'export_error.txt').write_text(traceback.format_exc())
    video_ok = False
    if teacher is not None and len(teacher.rows) > 1:
        try:
            render_recording(scene, out, task['video'], cfg['review_video_fps'])
            validate_videos(out)
            video_ok = True
        except Exception as exc:
            export_error = export_error or f'{type(exc).__name__}: {exc}'
            (out/'video_error.txt').write_text(traceback.format_exc())
    result.update(data_validated=data is not None, videos_completed=video_ok, export_error=export_error)
    write_json(out/'result.json', result)
    return {'physics_passed': passed, 'data_validated': data is not None, 'videos_completed': video_ok,
            'failure': failure or export_error, 'data': data, 'offset_xy_m': offset.tolist()}


def update_index(out, manifest):
    episodes = manifest['episodes']
    n = len(episodes)
    count = manifest['config']['count']
    rng = np.random.default_rng(manifest['config']['seed'])
    order = rng.permutation(count)
    a = int(np.floor(count*.8)); b = int(np.floor(count*.1))
    if count >= 3:
        b = max(1, b); a = min(a, count-b-1)
    split_names = {int(x): name for name, ids in [('train', order[:a]), ('validation', order[a:a+b]), ('test', order[a+b:])] for x in ids}
    if manifest['config'].get('splits') == [100, 0, 0]:
        split_names = {i: 'train' for i in range(count)}
    grouped = {k: [] for k in ['train', 'validation', 'test']}
    for i, episode in enumerate(episodes):
        name = split_names[i]
        episode['split'] = name
        grouped[name].append(episode['episode_id'])
    write_json(out/'splits.json', {'whole_episode_split': True, 'human_review_required': True,
                                  'usable_for_training': False, 'episodes': grouped})
    previous = {}
    if (out/'review.csv').exists():
        with (out/'review.csv').open(newline='') as f:
            previous = {r['episode_id']: r for r in csv.DictReader(f)}
    with (out/'review.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode_id', 'split', 'decision', 'notes'])
        for ep in episodes:
            row = previous.get(ep['episode_id'], {})
            writer.writerow([ep['episode_id'], ep['split'], row.get('decision', 'pending'), row.get('notes', '')])
    # Compact visual index: one grip still per episode, no additional force field.
    for start in range(0, n, 25):
        page = Image.new('RGB', (5*256, 5*215), '#17212b')
        draw = ImageDraw.Draw(page)
        for k, ep in enumerate(episodes[start:start+25]):
            x, y = (k % 5)*256, (k//5)*215
            still = out/ep['path']/'stills/five_finger_grip_hold_detail.png'
            if still.exists():
                with Image.open(still) as im:
                    page.paste(im.resize((256, 192)), (x, y))
            draw.text((x+4, y+195), ep['episode_id']+' / '+ep['split'], fill='white')
        page.save(out/f'review_sheet_{start//25+1:02d}.jpg', quality=90)


def validate_config(cfg):
    if cfg['count'] < 1 or cfg['max_attempts'] < cfg['count']:
        raise ValueError('Positive count and max_attempts >= count required')
    if (cfg['state_hz'], cfg['image_fps'], cfg['image_width'], cfg['image_height']) != (50, 25, 640, 480):
        raise ValueError('This schema requires 50 Hz states, 25 fps 640x480 images')
    if list(cfg['cameras']) not in (['head', 'left_wrist', 'right_wrist'], ['head']):
        raise ValueError('Exactly head, left_wrist, right_wrist cameras, or the head-only task 009 view')
    expected_views = {name: f'{name}_preview' for name in cfg['cameras']}
    if dict(cfg['cameras']) != expected_views:
        raise ValueError('Policy camera names must map one-to-one onto their preview cameras')
    if not 1 <= cfg['review_video_fps'] <= 60 or not 1 <= cfg['jpeg_quality'] <= 100:
        raise ValueError('Invalid video FPS or JPEG quality')
    if len(cfg['position_range_m']) != 2 or not all(0 < x <= .02 for x in cfg['position_range_m']):
        raise ValueError('Position ranges must be positive and at most 2 cm')
    region = cfg.get('sampling_region', 'rectangle')
    if region not in ('rectangle', 'disk'):
        raise ValueError('sampling_region must be rectangle or disk')
    if region == 'disk':
        radius = cfg.get('position_radius_m', 0.)
        if not (np.isfinite(radius) and 0 < radius <= .02 and
                np.allclose(cfg['position_range_m'], [radius, radius], atol=1e-12, rtol=0)):
            raise ValueError('Disk radius must be positive, at most 2 cm, and match the XY bounding ranges')
    if cfg['splits'] not in ([80, 10, 10], [100, 0, 0]):
        raise ValueError('Supported whole-episode splits: historical 80/10/10 or new 100/0/0')


def recover_interrupted(out, manifest):
    """Recover the rename/manifest transaction, or retain incomplete work and skip it."""
    known = {r['episode_id'] for r in manifest['episodes']}
    for entry in manifest['attempts']:
        if entry['status'] != 'running':
            continue
        episode_id = entry['episode_id']
        moved = out/'episodes'/episode_id
        path = moved if moved.exists() else out/entry['path']
        try:
            result = json.loads((path/'result.json').read_text())
            video = json.loads((path/'video_manifest.json').read_text())
            if not (result['physics_passed'] and result['data_validated'] and result['videos_completed'] and video['completed']):
                raise ValueError('Incomplete or failed export')
            if not all((path/name).is_file() for name in video['files']):
                raise ValueError('Missing video')
            data = validate_episode(path/'episode.hdf5')
            validate_videos(path)
        except (FileNotFoundError, KeyError, ValueError, AssertionError, OSError):
            entry['status'] = 'interrupted'
            if moved.exists():
                raise ValueError(f'Unverified episode at {moved}; retain and inspect before continuing')
            continue
        if path != moved:
            moved.parent.mkdir(exist_ok=True)
            path.rename(moved)
        entry.update(status='validated', path=str(moved.relative_to(out)), data=data)
        if episode_id not in known:
            manifest['episodes'].append({'episode_id': episode_id, 'path': entry['path'],
                                         'offset_xy_m': entry['offset_xy_m'], 'data': data})
            known.add(episode_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/task3_vision.yaml')
    parser.add_argument('--output', type=Path, default=Path(os.environ.get('R1_OUTPUT_DIR', ROOT/'outputs/phase3-vision')))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--preflight', type=Path, help='Current task-005 nine-position preflight.json')
    parser.add_argument('--count', type=int, help='Pilot override; default 100')
    parser.add_argument('--review-video-fps', type=int, help='Local preview override; formal server default 25')
    args = parser.parse_args()
    hashes = source_hashes()
    if args.resume:
        if args.count is not None or args.review_video_fps is not None:
            parser.error('Resume uses the original saved config; do not override count or FPS')
        out = args.resume.resolve()
        manifest = json.loads((out/'manifest.json').read_text())
        if manifest['source_hashes'] != hashes:
            raise ValueError('Source/config changed since batch creation; use a new batch')
        cfg = manifest['config']
    else:
        cfg = yaml.safe_load(args.config.read_text())
        if args.count is not None:
            cfg['count'] = args.count
        if args.review_video_fps is not None:
            cfg['review_video_fps'] = args.review_video_fps
        validate_config(cfg)
        preflight_receipt = None
        if cfg.get('preflight_required'):
            if args.preflight is None:
                parser.error('Task 005 collection requires --preflight PATH/preflight.json')
            from .pipeline_checks import read_preflight
            _, preflight_receipt = read_preflight(args.preflight, cfg)
        out = (args.output/datetime.now(timezone.utc).strftime('batch_%Y%m%dT%H%M%S_%fZ')).resolve()
        out.mkdir(parents=True, exist_ok=False)
        manifest = {'config': cfg, 'source_hashes': hashes, 'episodes': [], 'attempts': [],
                    'status': 'preparing', 'human_accepted': False, 'dataset_eligible': False,
                    'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    'worktree_dirty': bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())}
        if preflight_receipt is not None:
            manifest['preflight'] = preflight_receipt
        (out/'collection_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    validate_config(cfg)
    if cfg.get('preflight_required'):
        from .pipeline_checks import read_preflight
        preflight_report, receipt = read_preflight(manifest['preflight']['path'], cfg)
        if receipt != manifest['preflight']:
            raise ValueError('Preflight receipt changed; retain batch and investigate')
    print(f'Batch: {out}', flush=True)
    with (out/'.collection.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            manifest = json.loads((out/'manifest.json').read_text())
            recover_interrupted(out, manifest)
        # Reference is solved once. Every randomized episode uses the same home.
        if 'fixed_home_left' not in manifest:
            ref = out/'reference'
            ref.mkdir(exist_ok=True)
            task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
            scene = prepare(ROOT/cfg['scene_config'], task, ref)
            manifest['fixed_home_left'] = scene.metadata['config']['robot']['home_left']
            if cfg.get('preflight_required') and not np.allclose(
                    manifest['fixed_home_left'], preflight_report['fixed_home_left'], atol=1e-12, rtol=0):
                raise ValueError('Collection home must match the checked common preflight home')
            write_json(out/'manifest.json', manifest)
        task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
        scene_cfg = yaml.safe_load((ROOT/cfg['scene_config']).read_text())
        manifest['status'] = 'collecting'
        write_json(out/'manifest.json', manifest)
        try:
            while len(manifest['episodes']) < cfg['count'] and len(manifest['attempts']) < cfg['max_attempts']:
                i = len(manifest['attempts'])
                offset = position_for_attempt(i, cfg['seed'], cfg['position_range_m'],
                                              cfg.get('sampling_region', 'rectangle'), cfg.get('position_radius_m'))
                attempt = out/f'attempts/attempt_{i:04d}'
                episode_id = f'episode_{len(manifest["episodes"]):04d}'
                entry = {'attempt': i, 'episode_id': episode_id, 'offset_xy_m': offset.tolist(),
                         'path': str(attempt.relative_to(out)), 'status': 'running'}
                # Write before starting: after interruption never overwrite an attempt.
                manifest['attempts'].append(entry)
                write_json(out/'manifest.json', manifest)
                if attempt.exists():
                    raise FileExistsError(attempt)
                result = run_attempt(attempt, cfg, task, scene_cfg, manifest['fixed_home_left'], offset, episode_id)
                entry.update(result)
                good = result['physics_passed'] and result['data_validated'] and result['videos_completed']
                entry['status'] = 'validated' if good else 'failed'
                if good:
                    dest = out/'episodes'/episode_id
                    dest.parent.mkdir(exist_ok=True)
                    attempt.rename(dest)
                    entry['path'] = str(dest.relative_to(out))
                    manifest['episodes'].append({'episode_id': episode_id, 'path': entry['path'],
                                                  'offset_xy_m': offset.tolist(), 'data': result['data']})
                write_json(out/'manifest.json', manifest)
                print(f'{len(manifest["episodes"])}/{cfg["count"]} validated, attempt {i}: {entry["status"]} {result["failure"] or ""}', flush=True)
        finally:
            update_index(out, manifest)
            manifest['status'] = 'complete_pending_human_review' if len(manifest['episodes']) == cfg['count'] else 'incomplete'
            manifest['successful_episodes'] = len(manifest['episodes'])
            manifest['total_bytes'] = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            write_json(out/'manifest.json', manifest)
        print(json.dumps({'batch': str(out), 'status': manifest['status'], 'successful_episodes': len(manifest['episodes']),
                          'attempts': len(manifest['attempts']), 'human_review_required': True}), flush=True)
        if len(manifest['episodes']) != cfg['count']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
