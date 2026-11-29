"""Vision-only episode format: sparse JPEG frames and causal 50 Hz state/action pairs."""
from io import BytesIO
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from PIL import Image

LEFT = np.r_[np.arange(5), np.arange(10, 16)]
FORMAT = 'r1_vision_episode_v1'


def load_sample(path, index, chunk_size=100):
    """Reference reader for future ACT loaders. Never exposes privileged audit fields."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    with h5py.File(path, 'r') as f:
        if f.attrs.get('format') != FORMAT or not f.attrs.get('complete', False):
            raise ValueError('Incomplete or unsupported episode')
        n = len(f['action'])
        if not 0 <= index < n:
            raise IndexError(index)
        image_index = int(f['observations/image_frame_index'][index])
        names = json.loads(f.attrs['camera_names'])
        images = np.stack([np.asarray(Image.open(BytesIO(
            f[f'observations/images/{name}'][image_index].tobytes())).convert('RGB')) for name in names])
        valid = min(chunk_size, n-index)
        actions = np.zeros((chunk_size, 11), dtype=np.float32)
        actions[:valid] = f['action'][index:index+valid]
        mask = np.arange(chunk_size) >= valid
        return {'images': images, 'qpos': f['observations/qpos'][index],
                'actions': actions, 'is_pad': mask}


def validate_episode(path, decode_all=True):
    with h5py.File(path, 'r') as f:
        assert f.attrs['format'] == FORMAT and f.attrs['complete']
        names = json.loads(f.attrs['camera_names'])
        assert names in (['head', 'left_wrist', 'right_wrist'], ['head'])
        n = len(f['time']); m = len(f['observations/image_time'])
        assert n > 1 and f['action'].shape == f['observations/qpos'].shape == (n, 11)
        t = f['time'][:]; image_t = f['observations/image_time'][:]
        indices = f['observations/image_frame_index'][:]
        assert np.isfinite(t).all() and abs(t[0]) < 1e-9
        assert np.allclose(np.diff(t), .02, atol=1e-8)
        assert np.allclose(np.diff(image_t), .04, atol=1e-8)
        assert indices.shape == (n,) and indices.min() == 0 and indices.max() < m
        age = t-image_t[indices]
        assert age.min() > -1e-8 and age.max() <= .02+1e-8
        q = f['observations/qpos'][:]; a = f['action'][:]
        assert np.isfinite(q).all() and np.isfinite(a).all()
        assert np.all(a[:, 5:] >= 0) and np.all(a[:, 5:] <= 1)
        limits = json.loads(f.attrs['arm_action_limits_rad'])
        assert np.all(a[:, :5] >= np.asarray(limits)[:, 0]-1e-6)
        assert np.all(a[:, :5] <= np.asarray(limits)[:, 1]+1e-6)
        all_paths = []
        f.visit(all_paths.append)
        assert not any(any(s in p.lower() for s in ['tactile', 'force', 'contact', 'bottle', 'stage']) for p in all_paths)
        for name in names:
            frames = f[f'observations/images/{name}']
            assert len(frames) == m
            for i in (range(m) if decode_all else sorted({0, m//2, m-1})):
                with Image.open(BytesIO(frames[i].tobytes())) as im:
                    assert im.format == 'JPEG' and im.size == (640, 480)
                    im.load()
    # Exercise tail padding; future actions are labels, never an observation.
    sample = load_sample(path, n-1, 8)
    assert sample['images'].shape == (len(names), 480, 640, 3)
    assert sample['is_pad'].tolist() == [False]+[True]*7
    return {'valid': True, 'state_action_samples': n, 'image_samples_per_camera': m,
            'camera_names': names,
            'max_image_age_s': float(age.max()), 'all_jpegs_decoded': decode_all,
            'file_bytes': Path(path).stat().st_size}


def export_episode(scene, teacher, out, cfg, episode_id):
    out = Path(out)
    rows = teacher.rows
    if len(teacher.commands) != len(rows)-1:
        raise ValueError('One command per completed control interval required')
    times = np.asarray([r['time'] for r in rows[:-1]])
    command_t = np.asarray([r['time'] for r in teacher.commands])
    if not np.allclose(times, command_t, atol=1e-9):
        raise ValueError('Pre-action observation / command timestamps do not match')
    stride = round(cfg['state_hz']/cfg['image_fps'])
    image_rows = np.arange(0, len(times), stride)
    image_index = np.arange(len(times))//stride  # most recent frame, NEVER future nearest frame
    qa = [scene.model.jnt_qposadr[scene.joint_ids[i]] for i in LEFT]
    q = np.asarray([r['qpos'][qa] for r in rows[:-1]], dtype=np.float32)
    actions = np.asarray([r['action'][LEFT] for r in teacher.commands], dtype=np.float32)
    partial = out/'episode.partial.hdf5'
    target = out/'episode.hdf5'
    if partial.exists() or target.exists():
        raise FileExistsError('Episode export cannot overwrite existing data')
    saved = (scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.ctrl.copy(), float(scene.data.time))
    try:
        with h5py.File(partial, 'w') as f, mujoco.Renderer(scene.model, cfg['image_height'], cfg['image_width']) as renderer:
            f.attrs.update(format=FORMAT, complete=False, episode_id=episode_id,
                           human_accepted=False, dataset_eligible=False,
                           camera_names=json.dumps(list(cfg['cameras'])), image_encoding='jpeg_rgb',
                           jpeg_quality=cfg['jpeg_quality'], state_hz=50, image_fps=25,
                           qpos_units='11 actual joint positions, radians',
                           action_units='first 5 arm radians, last 6 hand joint_fraction [0,1]',
                           action_alignment='observation at t -> command applied during [t,t+0.02)',
                           image_alignment='latest image at or before state time, no future frame',
                           channel_names=json.dumps([scene.channels[i]['name'] for i in LEFT]),
                           arm_action_limits_rad=json.dumps([scene.channels[i]['range'] for i in LEFT[:5]]))
            f.create_dataset('time', data=times)
            f.create_dataset('action', data=actions, compression='gzip', shuffle=True)
            obs = f.create_group('observations')
            obs.create_dataset('qpos', data=q, compression='gzip', shuffle=True)
            obs.create_dataset('image_time', data=times[image_rows])
            obs.create_dataset('image_frame_index', data=image_index.astype(np.int32))
            group = obs.create_group('images')
            datasets = {name: group.create_dataset(name, (len(image_rows),), dtype=h5py.vlen_dtype(np.dtype('uint8')))
                        for name in cfg['cameras']}
            for frame, i in enumerate(image_rows):
                row = rows[i]
                scene.data.qpos[:], scene.data.qvel[:], scene.data.ctrl[:], scene.data.time = row['qpos'], row['qvel'], row['ctrl'], row['time']
                mujoco.mj_forward(scene.model, scene.data)
                for name, camera in cfg['cameras'].items():
                    renderer.update_scene(scene.data, camera=camera)
                    stream = BytesIO()
                    Image.fromarray(renderer.render()).save(stream, format='JPEG', quality=cfg['jpeg_quality'], subsampling=0)
                    datasets[name][frame] = np.frombuffer(stream.getvalue(), dtype=np.uint8)
                if frame % 125 == 0:
                    print(f'Raw RGB export: {frame}/{len(image_rows)} synchronized frames', flush=True)
            f.attrs['complete'] = True
        report = validate_episode(partial)
        partial.rename(target)
        (out/'data_validation.json').write_text(json.dumps(report, indent=2)+'\n')
        return report
    finally:
        scene.data.qpos[:], scene.data.qvel[:], scene.data.ctrl[:], scene.data.time = saved
        mujoco.mj_forward(scene.model, scene.data)
