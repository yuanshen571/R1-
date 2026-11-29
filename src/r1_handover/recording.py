"""Render recorded physics states to human-review videos; no physics rerun or resampling of actions."""
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def bottle_visibility(scene, path=None):
    """Visible / unoccluded bottle silhouette pixels at the same camera pose.

    Only rendering groups change temporarily. The physics state is untouched.
    """
    m, d = scene.model, scene.data
    ids = np.where(m.geom_bodyid == scene.bottle_body)[0]
    with mujoco.Renderer(m, height=480, width=640) as renderer:
        renderer.update_scene(d, camera='head_preview')
        if path is not None:
            Image.fromarray(renderer.render()).save(path)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera='head_preview')
        visible = renderer.render()
        count = int(np.count_nonzero(np.isin(visible[:, :, 0], ids) &
                                    (visible[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)))
        groups = m.geom_group.copy()
        try:
            m.geom_group[:] = 5
            m.geom_group[ids] = 0
            option = mujoco.MjvOption()
            option.geomgroup[:] = 0
            option.geomgroup[0] = 1
            renderer.update_scene(d, camera='head_preview', scene_option=option)
            isolated = renderer.render()
            total = int(np.count_nonzero(np.isin(isolated[:, :, 0], ids) &
                                        (isolated[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)))
        finally:
            m.geom_group[:] = groups
    return {'visible_pixels': count, 'unoccluded_pixels_in_frame': total,
            'visible_fraction': count/total if total else 0.,
            'calibration': 'UNVERIFIED_PREVIEW_ONLY',
            'note': 'Ratio measures occlusion within the image; not a camera calibration or detector score.'}


def labelled(frame, lines):
    result = Image.fromarray(frame)
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, result.width, 16*len(lines)+8), fill=(12, 18, 25))
    for i, line in enumerate(lines):
        draw.text((8, 4+16*i), line, fill='white')
    return np.asarray(result)


def render_recording(scene, out, cfg, fps=None, video_out=None):
    import imageio_ffmpeg
    out = Path(out)
    video_out = out if video_out is None else Path(video_out)
    video_out.mkdir(parents=True, exist_ok=True)
    trace = np.load(out/'trajectory.npz', allow_pickle=False)
    summary = json.loads((out/'result.json').read_text())
    times = trace['time']
    fps = cfg['fps'] if fps is None else fps
    if not 1 <= fps <= 60:
        raise ValueError('Video FPS must be in [1,60]')
    # Each output samples a state from the exact saved trajectory, with real simulation timestamps.
    requested = np.arange(0, times[-1]+1e-8, 1/fps)
    right = np.clip(np.searchsorted(times, requested), 0, len(times)-1)
    left = np.maximum(0, right-1)
    indices = np.where(np.abs(times[left]-requested) < np.abs(times[right]-requested), left, right)
    writers, renderers = [], []
    old_state = (scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.ctrl.copy(), float(scene.data.time))
    completed = False
    try:
        observation_cameras = cfg.get('observation_cameras', ['head_preview', 'left_wrist_preview', 'right_wrist_preview'])
        if len(observation_cameras) not in (1, 2, 3):
            raise ValueError('Review export supports one to three observation cameras')
        observation_size = {1: [640, 480], 2: [1280, 480], 3: [1280, 960]}[len(observation_cameras)]
        sizes = [cfg['overview_size'], cfg['detail_size'], observation_size]
        files = ['overview.mp4', cfg.get('detail_filename', 'handover_closeup.mp4'), 'observations.mp4']
        for name, size in zip(files, sizes, strict=True):
            writer = imageio_ffmpeg.write_frames(str(video_out/name), size, fps=fps,
                                                 codec='libx264', quality=7,
                                                 pix_fmt_out='yuv420p', macro_block_size=2)
            writer.send(None)
            writers.append(writer)
        wide = mujoco.Renderer(scene.model, height=sizes[0][1], width=sizes[0][0])
        detail = mujoco.Renderer(scene.model, height=sizes[1][1], width=sizes[1][0])
        obs = mujoco.Renderer(scene.model, height=480, width=640)
        renderers.extend([wide, detail, obs])
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.3, 0, .97]
        camera.distance, camera.azimuth, camera.elevation = 2.15, 135, -18
        near = mujoco.MjvCamera()
        near.distance, near.azimuth, near.elevation = cfg['closeup_distance'], cfg['closeup_azimuth'], -15
        # Fixed closeup frame avoids the impression of teleporting an object with an auto-follow view.
        near.lookat[:] = cfg.get('closeup_lookat', [.33, .06, .98])
        for n, i in enumerate(indices):
            scene.data.qpos[:] = trace['qpos'][i]
            scene.data.qvel[:] = trace['qvel'][i]
            scene.data.ctrl[:] = trace['ctrl'][i]
            scene.data.time = times[i]
            mujoco.mj_forward(scene.model, scene.data)
            title = f"t={times[i]:.2f}s   {trace['stage'][i]}"
            if summary.get('run_kind') == 'policy_rollout':
                state = 'ACT POLICY: TASK SUCCESS' if summary['task_success'] else 'ACT POLICY: TASK NOT COMPLETED'
            else:
                state = 'PHYSICS PASS - HUMAN REVIEW PENDING' if summary['physics_passed'] else 'FAILED RUN - NOT A DEMONSTRATION'
            wide.update_scene(scene.data, camera=camera)
            wide_frame = labelled(wide.render(), [title, state])
            writers[0].send(wide_frame)
            detail.update_scene(scene.data, camera=near)
            detail_frame = labelled(detail.render(), [title, state])
            writers[1].send(detail_frame)
            phase = str(trace['stage'][i])
            stills = video_out/'stills'
            stills.mkdir(exist_ok=True)
            if not (stills/f'{phase}_detail.png').exists():
                Image.fromarray(detail_frame).save(stills/f'{phase}_detail.png')
                Image.fromarray(wide_frame).save(stills/f'{phase}_overview.png')
            if summary.get('run_kind') == 'policy_rollout' and n % max(1, round(fps*2)) == 0:
                Image.fromarray(detail_frame).save(stills/f't_{times[i]:06.2f}_detail.png')
                Image.fromarray(wide_frame).save(stills/f't_{times[i]:06.2f}_overview.png')
            tiles = []
            for name in observation_cameras:
                obs.update_scene(scene.data, camera=name)
                tiles.append(labelled(obs.render(), [title, name+' / uncalibrated']))
            if len(observation_cameras) == 1:
                writers[2].send(tiles[0])
                if n % max(1, fps*5) == 0:
                    print(f'Video: {n}/{len(indices)} frames', flush=True)
                continue
            if len(observation_cameras) == 2:
                writers[2].send(np.concatenate(tiles, axis=1))
                if n % max(1, fps*5) == 0:
                    print(f'Video: {n}/{len(indices)} frames', flush=True)
                continue
            tile = np.zeros((480, 640, 3), dtype=np.uint8)
            if 'hand_normal_force_N' in trace:
                forces = trace['hand_normal_force_N'][i]
                lines = [state, title, 'Simulated normal force (N), not O6 pressure data',
                         'palm, thumb, index, middle, ring, pinky',
                         'L: '+np.array2string(forces[0], precision=2),
                         'R: '+np.array2string(forces[1], precision=2),
                         'Object pose is teacher/evaluation information only.']
            else:
                lines = [state, title, 'VISION + JOINTS / NO TACTILE OBSERVATIONS',
                         'Raw RGB images are stored separately without overlays.',
                         'Object pose is teacher/evaluation information only.']
            tiles.append(labelled(tile, lines))
            writers[2].send(np.concatenate([np.concatenate(tiles[:2], axis=1),
                                           np.concatenate(tiles[2:], axis=1)], axis=0))
            if n % max(1, fps*5) == 0:
                print(f'Video: {n}/{len(indices)} frames', flush=True)
        completed = True
    finally:
        for writer in writers:
            writer.close()
        for renderer in renderers:
            renderer.close()
        q, v, ctrl, t = old_state
        scene.data.qpos[:], scene.data.qvel[:], scene.data.ctrl[:], scene.data.time = q, v, ctrl, t
        mujoco.mj_forward(scene.model, scene.data)
        (video_out/'video_manifest.json').write_text(json.dumps({
            'completed': completed, 'fps': fps, 'frames': len(indices),
            'simulated_duration_s': float(times[-1]), 'playback_duration_s': len(indices)/fps,
            'files': files, 'source': 'trajectory.npz: sampled saved physics states, no simulated object edits',
            'human_review_required': True, 'trajectory_path': str(out/'trajectory.npz'),
        }, indent=2)+'\n')
