"""Render/check the photo-aligned left O6 mount; never connects to a robot."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco
import numpy as np
from PIL import Image
import yaml

from r1_handover.runtime import Scene
from r1_handover.scene import ARM_SUFFIXES, ROOT, build


def render_left(scene, output, label):
    """Hide unrelated geometry in the preview only, then restore it for physics."""
    m, d = scene.model, scene.data
    colors = m.geom_rgba.copy()
    lights = m.light_diffuse.copy()
    headlight = m.vis.headlight.diffuse.copy()
    try:
        for gid in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[gid])).name
            name = m.geom(gid).name
            if body.startswith(('right_', 'rh_')) or (int(m.geom_bodyid[gid]) == 0 and name != 'floor') or body == 'bottle':
                m.geom_rgba[gid, 3] = 0
        m.light_diffuse[:] *= .5
        m.vis.headlight.diffuse[:] = [.3, .3, .3]
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.13, .18, 1.02]
        camera.distance, camera.azimuth, camera.elevation = .83, 180, -15
        with mujoco.Renderer(m, height=900, width=700) as renderer:
            renderer.update_scene(d, camera=camera)
            Image.fromarray(renderer.render()).save(output/f'{label}_left_front.png')
    finally:
        m.geom_rgba[:] = colors
        m.light_diffuse[:] = lights
        m.vis.headlight.diffuse[:] = headlight
    with mujoco.Renderer(m, height=480, width=640) as renderer:
        renderer.update_scene(d, camera='left_wrist_preview')
        Image.fromarray(renderer.render()).save(output/f'{label}_left_wrist.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/scene_left_mount_aligned_home.yaml')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/'outputs/left-mount-alignment'/datetime.now(timezone.utc).strftime('preview_%Y%m%dT%H%M%S_%fZ')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    new_cfg = yaml.safe_load(args.config.read_text())
    old_cfg = deepcopy(new_cfg)
    old_cfg['hands']['left']['rpy'] = [0., np.pi/2, 0.]
    scenes = {}
    for label, cfg in [('before', old_cfg), ('after', new_cfg)]:
        path = output/f'{label}.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        scene = Scene(build(path, output/label)[0])
        scenes[label] = scene
        render_left(scene, output, label)

    old, new = scenes['before'], scenes['after']
    bid = new.model.body('left_o6_mount').id
    old_bid = old.model.body('left_o6_mount').id
    previous = old.data.xmat[old_bid].reshape(3, 3).copy()
    current = new.data.xmat[bid].reshape(3, 3).copy()
    palm, fingers = current[:, 0], current[:, 2]
    wrist = new.model.body('left_wrist_roll_link').id
    checks = {
        'palm_points_up_at_recorded_home': bool(np.dot(palm, [0, 0, 1]) > .999),
        'fingers_forward_unchanged': bool(np.allclose(fingers, previous[:, 2], atol=1e-10)),
        'arm_joint_positions_unchanged': all(np.allclose(new.data.joint('left_'+n+'_joint').qpos,
                                                       old.data.joint('left_'+n+'_joint').qpos, atol=1e-12) for n in ARM_SUFFIXES),
        'wrist_frame_unchanged': bool(np.allclose(new.data.xmat[wrist], old.data.xmat[old.model.body('left_wrist_roll_link').id], atol=1e-12)),
        'left_mount_translation_unchanged': bool(np.allclose(new.model.body_pos[bid], old.model.body_pos[old_bid], atol=1e-12)),
        'no_initial_penetrations_over_2mm': not new.penetration_report(),
    }
    cid = new.model.camera('left_wrist_preview').id
    optical = -new.data.cam_xmat[cid].reshape(3, 3)[:, 2]
    checks['left_wrist_optical_axis_still_toward_fingers'] = bool(np.allclose(optical, fingers, atol=1e-10))
    initial_penetrations = new.penetration_report()
    action = new.get_action()
    max_mimic = new.mimic_error()
    # Two seconds of a static, gravity-compensated simulation hold. No old
    # demonstration trajectory, collection, policy or hardware command is run.
    for _ in range(200):
        new.set_compensated_action(action)
        new.step(.01)
        max_mimic = max(max_mimic, new.mimic_error())
    checks['static_hold_finite_and_no_warnings'] = bool(np.isfinite(new.data.qpos).all() and not any(w.number for w in new.data.warning))
    checks['static_hold_coupling_below_003rad'] = bool(max_mimic < .03)
    checks['no_final_penetrations_over_2mm'] = not new.penetration_report()
    report = {
        'kind': 'left_mount_direction_preview_and_static_simulation_only',
        'passed': all(checks.values()), 'checks': checks,
        'provisional_photo_alignment_not_metric_calibration': True,
        'old_left_mount_rpy_rad': old_cfg['hands']['left']['rpy'],
        'new_left_mount_rpy_rad': new_cfg['hands']['left']['rpy'],
        'rotation_about_parent_wrist_x_deg': -90,
        'left_arm_home_rad': new_cfg['robot']['home_left'],
        'new_palm_outward_world': palm.tolist(),
        'new_fingers_forward_world': fingers.tolist(),
        'max_static_hold_coupling_error_rad': float(max_mimic),
        'initial_penetrations_over_2mm': initial_penetrations,
        'final_penetrations_over_2mm': new.penetration_report(),
        'source_config': str(args.config.resolve()),
        'source_config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'old_model_and_data_modified': False,
        'grasp_trajectory_revalidated': False,
        'hardware_accessed': False,
    }
    (output/'alignment_check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(output), 'passed': report['passed'], 'checks': checks}, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
