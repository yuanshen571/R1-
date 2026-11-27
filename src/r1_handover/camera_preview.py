"""Read-only replay preview of a wrist direction correction. Never edits dataset."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import yaml

from .runtime import Scene
from .scene import ROOT, build


def label(frame, title, stage):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 38), fill='#15202b')
    draw.text((8, 5), title, fill='white')
    draw.text((8, 22), stage+' / pose replay only, not a policy result', fill='white')
    return image


def preview(source, output, config_path=ROOT/'configs/scene.yaml'):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new preview directory; source data is never overwritten')
    config = yaml.safe_load((source/'resolved_scene.yaml').read_text())
    correction = yaml.safe_load(Path(config_path).read_text())['cameras']['wrist_mounts']
    original = deepcopy(config)
    for side in ['left', 'right']:
        old = config['cameras']['wrist_mounts'][side]
        if not np.allclose(old['pos'], correction[side]['pos'], atol=1e-12):
            raise ValueError('Source lens position differs; this tool changes orientation only')
        old['xyaxes'] = correction[side]['xyaxes']
        old['calibration'] = correction[side]['calibration']
    output.mkdir(parents=True, exist_ok=False)
    path = output/'resolved_scene.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    old_scene = Scene(source/'generated/scene.xml')
    scene = Scene(build(path, output/'generated')[0])
    arrays = ['body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_bodyid',
              'geom_pos', 'geom_quat', 'geom_size', 'geom_contype', 'geom_conaffinity', 'geom_friction',
              'jnt_pos', 'jnt_axis', 'jnt_range', 'dof_damping', 'actuator_gainprm',
              'actuator_biasprm', 'actuator_ctrlrange', 'actuator_forcerange', 'eq_data',
              'qpos0', 'cam_pos', 'cam_bodyid', 'cam_fovy']
    identical = {key: bool(np.array_equal(getattr(old_scene.model, key), getattr(scene.model, key))) for key in arrays}
    if not all(identical.values()):
        raise ValueError('Correction changed physical arrays, camera center or FOV')
    trace = np.load(source/'trajectory.npz', allow_pickle=False)
    wanted = ['initial_settle', 'five_finger_grip_hold', 'left_lift_hold',
              'rightward_position_hold', 'leftward_position_hold']
    poses = [(name, int(np.flatnonzero(trace['stage'] == name)[-1])) for name in wanted
             if np.any(trace['stage'] == name)]
    if not poses:
        raise ValueError('No known demonstration stages in source trace')
    panel = Image.new('RGB', (1280, 480*len(poses)))
    before_head, after_head = None, None
    with mujoco.Renderer(old_scene.model, 480, 640) as before, mujoco.Renderer(scene.model, 480, 640) as after:
        for row, (stage, i) in enumerate(poses):
            for item in [old_scene, scene]:
                item.data.qpos[:], item.data.qvel[:], item.data.ctrl[:], item.data.time = (
                    trace['qpos'][i], trace['qvel'][i], trace['ctrl'][i], trace['time'][i])
                mujoco.mj_forward(item.model, item.data)
            before.update_scene(old_scene.data, camera='left_wrist_preview')
            after.update_scene(scene.data, camera='left_wrist_preview')
            a = label(before.render(), 'LEFT SOURCE: saved camera orientation', stage)
            b = label(after.render(), 'LEFT NEW: wrist -> fingers / roll NOT calibrated', stage)
            a.save(output/f'{stage}_left_before.png')
            b.save(output/f'{stage}_left_after.png')
            panel.paste(a, (0, 480*row)); panel.paste(b, (640, 480*row))
            if row == 0:
                before.update_scene(old_scene.data, camera='head_preview'); before_head = before.render().copy()
                after.update_scene(scene.data, camera='head_preview'); after_head = after.render().copy()
        panel.save(output/'left_before_after.jpg', quality=90)
    info = {}
    for side in ['left', 'right']:
        cid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, side+'_wrist_preview')
        bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, side+'_o6_mount')
        local_rotation = scene.data.xmat[bid].reshape(3, 3).T@scene.data.cam_xmat[cid].reshape(3, 3)
        direction, up = -local_rotation[:, 2], local_rotation[:, 1]
        if not np.allclose(direction, [0, 0, 1], atol=1e-10):
            raise ValueError('Optical axis must point from wrist to fingers')
        info[side] = {'position_in_hand_m': scene.model.cam_pos[cid].tolist(),
                      'forward_in_hand': direction.tolist(), 'image_up_in_hand': up.tolist(),
                      'source_xyaxes': original['cameras']['wrist_mounts'][side]['xyaxes'],
                      'new_xyaxes': config['cameras']['wrist_mounts'][side]['xyaxes']}
    report = {'source_run': str(source), 'preview_only': True, 'no_physics_steps': True,
              'no_dataset_or_checkpoint_modified': True, 'reference_photo_is_right_hand': True,
              'roll_extrinsics_and_fov_not_calibrated': True, 'cameras': info,
              'physical_and_position_arrays_equal': identical,
              'head_image_unchanged': bool(np.array_equal(before_head, after_head)),
              'stages': [{'stage': stage, 'source_time': float(trace['time'][i])} for stage, i in poses]}
    (output/'camera_check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(output), 'head_image_unchanged': report['head_image_unchanged'],
                      'optical_axis_in_hand': [0, 0, 1], 'preview_only': True}), flush=True)
    return output


def main():
    p = argparse.ArgumentParser(description='Preview corrected wrist direction without collecting/training')
    p.add_argument('--source-run', type=Path, required=True, help='Existing episode directory with trajectory/resolved scene')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    preview(a.source_run, a.output)


if __name__ == '__main__':
    main()
