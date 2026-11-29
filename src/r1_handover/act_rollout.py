"""Autonomous policy rollout. No teacher, IK planning or demonstration replay.

Only observation() reaches the policy. Ground truth/contact calculations below
are evaluation-only, never used to choose or repair a command.
"""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import h5py
import mujoco
import numpy as np
from PIL import Image
import torch
import yaml

from .act_data import digest, write_json
from .act_model import ACT
from .act_inference import TemporalEnsembler
from .act_evaluation import Evaluator
from .dataset import LEFT
from .recording import render_recording
from .runtime import Scene
from .scene import ROOT, build
from .sampling import sample_offset

UNUSED = np.r_[np.arange(5, 10), np.arange(16, 22)]


def select_offset(index, seed):
    rng = np.random.default_rng(seed)
    bounds = np.asarray(index['position_range_m'])
    old = np.asarray([e['offset_xy_m'] for e in index['episodes']])
    for _ in range(1000):
        candidate = sample_offset(rng, bounds, index.get('sampling_region', 'rectangle'), index.get('position_radius_m'))
        if np.min(np.linalg.norm(old-candidate, axis=1)) > 1e-6:
            return candidate
    raise ValueError('Could not select a new initial bottle position within the collected range')


def fresh_scene(index, out, seed):
    from copy import deepcopy
    config = deepcopy(index['simulation_scene_config'])
    offset = select_offset(index, seed)
    # Use the already resolved common home; no IK and no bottle-dependent arm reset.
    if config['bottle']['x'] is None:
        config['bottle']['edge_distance'] += float(offset[0])
    else:
        config['bottle']['x'] += float(offset[0])
    config['bottle']['y'] += float(offset[1])
    config['task']['name'] = '004_autonomous_act_policy'
    path = out/'resolved_scene.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    scene = Scene(build(path, out/'generated')[0])
    if scene.penetration_report():
        raise RuntimeError('Initial scene has invalid penetration')
    qa = [scene.model.jnt_qposadr[scene.joint_ids[i]] for i in LEFT]
    if not np.allclose(scene.data.qpos[qa], index['fixed_initial_left_qpos_rad'], atol=1e-7):
        raise ValueError('Rollout initial left-side state differs from training home')
    write_json(out/'initial_condition.json', {'seed': seed, 'offset_xy_m': offset.tolist(),
               'sampling_region': index.get('sampling_region', 'rectangle'),
               'position_radius_m': index.get('position_radius_m'),
               'within_training_range': True, 'different_from_all_training_offsets_by_more_than_m': 1e-6,
               'new_physics_instance': True, 'same_geometry_and_cameras': True,
               'no_teacher_or_ik': True})
    return scene


def observation(scene, renderer, cameras):
    """The policy's own RGB views and 11 actual joint angles. JPEG95 matches training."""
    images, streams = image_observation(scene, renderer, cameras)
    return images, joint_observation(scene), streams


def image_observation(scene, renderer, cameras):
    """Capture only when a new frame is due; never synthesize future images."""
    streams, decoded = [], []
    for name in cameras:
        renderer.update_scene(scene.data, camera=name+'_preview')
        stream = BytesIO()
        Image.fromarray(renderer.render()).save(stream, format='JPEG', quality=95, subsampling=0)
        value = stream.getvalue()
        with Image.open(BytesIO(value)) as im:
            decoded.append(np.asarray(im.convert('RGB')).copy())
        streams.append(value)
    return np.stack(decoded), streams


def joint_observation(scene):
    qa = [scene.model.jnt_qposadr[scene.joint_ids[i]] for i in LEFT]
    return scene.data.qpos[qa].astype(np.float32).copy()



def run(checkpoint_path, output_root, device='cuda', diagnostic_smoke=False, duration_override=None, video_fps=None,
        expected_task_profile=None):
    checkpoint_path = Path(checkpoint_path).resolve()
    training_dir = checkpoint_path.parent
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'r1_act_checkpoint_v1':
        raise ValueError('Unsupported checkpoint')
    cfg = checkpoint['fingerprint']['config']
    if expected_task_profile is not None and cfg.get('expected_task_profile') != expected_task_profile:
        raise ValueError('Checkpoint task profile mismatch; use the new task-specific final.pt')
    if cfg.get('cameras') not in (['head'], ['head', 'left_wrist']):
        raise ValueError('Checkpoint must declare the head-only or head+left_wrist policy views')
    cameras = list(cfg['cameras'])
    if checkpoint['fingerprint']['smoke_test'] and not diagnostic_smoke:
        raise ValueError('Smoke checkpoint cannot be presented as trained policy; explicit diagnostic mode required')
    from .collect import source_hashes
    hashes = source_hashes()
    if not diagnostic_smoke and checkpoint['fingerprint']['source_hashes'] != hashes:
        raise ValueError('Source/config changed after training; restore the trained version before formal rollout')
    if duration_override is not None and not diagnostic_smoke:
        raise ValueError('Short duration only permitted for explicitly labelled diagnostics')
    if not checkpoint['fingerprint']['smoke_test'] and checkpoint['step'] != cfg['steps']:
        raise ValueError('Use the predeclared final checkpoint for the first rollout')
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no automatic CPU fallback')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = ACT(cfg, pretrained=False).to(dev)
    model.load_state_dict(checkpoint['model']); model.eval()
    stats = {k: np.asarray(v, np.float32) for k, v in checkpoint['normalization'].items() if k.endswith(('_mean', '_std'))}
    index = json.loads((training_dir/'training_index.json').read_text())
    from .pipeline_checks import check_training_profile
    check_training_profile(index, cfg)
    dt, every = cfg['rollout']['control_dt'], cfg['rollout']['query_every']
    ensemble_enabled = cfg['rollout'].get('temporal_ensemble', False)
    image_dt = cfg['rollout'].get('image_dt', dt*every)
    if dt != .02 or image_dt < dt or abs(image_dt/dt-round(image_dt/dt)) > 1e-8:
        raise ValueError('50 Hz control and an integral causal image interval required')
    if ensemble_enabled and every != 1:
        raise ValueError('Temporal ensemble must query at every control step')
    if not ensemble_enabled and not 1 <= every <= cfg['chunk_size']:
        raise ValueError('Execution length must lie within the predicted chunk')
    image_every = round(image_dt/dt)
    ensemble = TemporalEnsembler(cfg['chunk_size'], 11, cfg['rollout'].get('temporal_ensemble_coefficient', .01)) if ensemble_enabled else None
    out = (Path(output_root)/datetime.now(timezone.utc).strftime('rollout_%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'provenance.json', {'checkpoint': str(checkpoint_path), 'checkpoint_sha256': digest(checkpoint_path),
               'rollout_source_hashes': hashes,
               'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
               'worktree_dirty': bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip()),
               'training_step': checkpoint['step'], 'diagnostic_smoke': diagnostic_smoke,
               'policy_inputs': ['head RGB', 'left wrist RGB', 'left 11 actual joint angles'],
               'teacher_fallback': False, 'temporal_ensemble': ensemble_enabled,
               'temporal_ensemble_coefficient': ensemble.coefficient if ensemble else None,
               'chunk_size': cfg['chunk_size'], 'query_every_control_steps': every,
               'control_hz': 1/dt, 'image_hz': 1/image_dt,
               'model_revision': cfg.get('model_revision', 'legacy_v1'),
               'evaluation_type': 'one exploratory closed-loop run, not independent test-set success rate'})
    scene = fresh_scene(index, out, cfg['rollout']['seed'])
    task = index['simulation_task_config']
    evaluator = Evaluator(scene, task)
    m, d = scene.model, scene.data
    duration = cfg['rollout']['duration_s'] if duration_override is None else duration_override
    if not np.isfinite(duration) or duration < dt or abs(duration/dt-round(duration/dt)) > 1e-8:
        raise ValueError('Duration must be a positive multiple of 0.02 s')
    steps, substeps = round(duration/dt), round(dt/m.opt.timestep)
    action = scene.get_action()
    bounds = np.asarray([c['range'] for c in scene.channels])[LEFT]
    rows, queries = [], []
    max_depth, max_mimic, max_clip, clipped_values = 0., 0., 0., 0
    failure, wall = None, time.monotonic()

    def record():
        rows.append({'time': float(d.time), 'stage': 'act_policy_autonomous', 'qpos': d.qpos.copy(),
                     'qvel': d.qvel.copy(), 'action': action.copy(), 'ctrl': d.ctrl.copy()})

    record()
    print(f'Autonomous rollout: {out}', flush=True)
    with mujoco.Renderer(m, 480, 640) as renderer, h5py.File(out/'policy_observations.hdf5', 'w') as obs_file:
        obs_file.attrs.update(complete=False, cameras=json.dumps(cameras),
                              note='Only actual policy inputs; separate trajectory.npz contains privileged replay state')
        n_queries = (steps+every-1)//every
        t_store = obs_file.create_dataset('time', (n_queries,), dtype='f8')
        image_time_store = obs_file.create_dataset('image_time', (n_queries,), dtype='f8')
        q_store = obs_file.create_dataset('qpos', (n_queries, 11), dtype='f4')
        images_group = obs_file.create_group('images')
        image_store = {name: images_group.create_dataset(name, (n_queries,), dtype=h5py.vlen_dtype(np.dtype('uint8')))
                       for name in cameras}
        try:
            images = streams = image_time = None
            for step in range(steps):
                if step % every == 0:
                    if images is None or step % image_every == 0:
                        images, streams = image_observation(scene, renderer, cameras)
                        image_time = float(d.time)
                    qpos = joint_observation(scene)
                    with torch.inference_mode():
                        q = torch.from_numpy((qpos-stats['qpos_mean'])/stats['qpos_std']).to(dev)[None]
                        rgb = torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(dev).float()[None]/255.
                        start = time.monotonic()
                        pred, _, _ = model(q, rgb)
                        predicted = pred[0].cpu().numpy()*stats['action_std']+stats['action_mean']
                    if not np.isfinite(predicted).all():
                        raise RuntimeError('Non-finite policy command')
                    i = len(queries)
                    t_store[i], q_store[i] = float(d.time), qpos
                    image_time_store[i] = image_time
                    for name, stream in zip(cameras, streams, strict=True):
                        image_store[name][i] = np.frombuffer(stream, dtype=np.uint8)
                    queries.append({'time': float(d.time), 'image_time': image_time, 'prediction': predicted.copy(),
                                    'inference_wall_s': time.monotonic()-start})
                requested = ensemble.update(step, predicted) if ensemble else predicted[step % every]
                clipped = np.clip(requested, bounds[:, 0], bounds[:, 1])
                if step % every == 0:
                    queries[-1].update(requested_action=requested.copy(), clipped_action=clipped.copy(),
                                       ensemble_count=ensemble.last_count if ensemble else 1)
                clipped_values += int(np.count_nonzero(requested != clipped))
                max_clip = max(max_clip, float(np.max(np.abs(requested-clipped))))
                action[LEFT] = clipped
                # The right-side targets are never supplied by the model.
                scene.set_compensated_action(action)
                try:
                    for _ in range(substeps):
                        mujoco.mj_step(m, d)
                        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                            raise RuntimeError('Non-finite simulation state')
                        mujoco.mj_forward(m, d)
                        max_depth = max(max_depth, max((max(0., -float(c.dist)) for c in d.contact[:d.ncon]), default=0.))
                        max_mimic = max(max_mimic, scene.mimic_error())
                        if max_depth > task['validation']['max_penetration_m']:
                            raise RuntimeError('Policy exceeded unchanged 2 mm penetration threshold')
                        if max_mimic > .03 or any(w.number for w in d.warning):
                            raise RuntimeError('Policy violated coupling/numeric stability limits')
                finally:
                    record()
                evaluator.observe(action, dt)
                if step % 100 == 0:
                    print(f'Policy: simulation t={d.time:.2f}s, events={list(evaluator.events)}', flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            failure = f'{type(exc).__name__}: {exc}'
            (out/'failure.txt').write_text(traceback.format_exc())
        finally:
            obs_file.attrs.update(complete=failure is None, valid_queries=len(queries))
            np.savez_compressed(out/'trajectory.npz', **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
            np.savez_compressed(out/'policy_queries.npz', time=np.asarray([q['time'] for q in queries]),
                                image_time=np.asarray([q['image_time'] for q in queries]),
                                prediction=np.asarray([q['prediction'] for q in queries]),
                                requested_action=np.asarray([q['requested_action'] for q in queries if 'requested_action' in q]),
                                clipped_action=np.asarray([q['clipped_action'] for q in queries if 'clipped_action' in q]),
                                ensemble_count=np.asarray([q['ensemble_count'] for q in queries if 'ensemble_count' in q]),
                                inference_wall_s=np.asarray([q['inference_wall_s'] for q in queries]))
    result = evaluator.summary(duration)
    result.update(run_kind='policy_rollout', physics_passed=failure is None, failure=failure,
                  task_success=result['task_success'] and failure is None,
                  duration_s=float(d.time), requested_duration_s=duration, wall_time_s=time.monotonic()-wall,
                  max_penetration_m=max_depth, max_mimic_error_rad=max_mimic,
                  numeric_warnings=[int(w.number) for w in d.warning],
                  clipped_action_values=clipped_values, max_action_clipping_native_units=max_clip,
                  human_review_required=True, diagnostic_smoke=diagnostic_smoke,
                  real_time_performance_not_established=True)
    write_json(out/'result.json', result)
    video = dict(task['video'], observation_cameras=task['video'].get(
        'observation_cameras', [f'{name}_preview' for name in cameras]))
    try:
        render_recording(scene, out, video, cfg['rollout']['video_fps'] if video_fps is None else video_fps)
        from .collect import validate_videos
        validate_videos(out)
        result['videos_completed'] = True
    except Exception as exc:
        result.update(videos_completed=False, video_error=f'{type(exc).__name__}: {exc}')
        (out/'video_error.txt').write_text(traceback.format_exc())
    write_json(out/'result.json', result)
    print(json.dumps({'output': str(out), 'task_success': result['task_success'],
                      'physics_passed': result['physics_passed'], 'videos_completed': result['videos_completed']}), flush=True)
    return out, result


def main():
    p = argparse.ArgumentParser(description='One autonomous ACT rollout, retaining failures and videos')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path(os.environ.get('R1_OUTPUT_DIR', 'outputs/phase4-act')))
    p.add_argument('--device', default='cuda')
    p.add_argument('--diagnostic-smoke', action='store_true')
    p.add_argument('--duration', type=float)
    p.add_argument('--video-fps', type=int)
    p.add_argument('--expected-task-profile', help='Reject checkpoints from other task versions before rollout')
    a = p.parse_args()
    _, result = run(a.checkpoint, a.output, a.device, a.diagnostic_smoke, a.duration, a.video_fps, a.expected_task_profile)
    if not result['videos_completed'] or (not a.diagnostic_smoke and not result['task_success']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
