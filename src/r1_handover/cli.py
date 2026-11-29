import argparse
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from .runtime import Scene
from .scene import ROOT, build


def output_folder():
    return Path(os.environ.get('R1_OUTPUT_DIR', ROOT/'outputs/phase1'))


def render(scene, out):
    from PIL import Image
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.30, 0, 0.95]
    camera.distance = 2.35
    camera.azimuth = 135
    camera.elevation = -18
    with mujoco.Renderer(scene.model, height=720, width=960) as renderer:
        renderer.update_scene(scene.data, camera=camera)
        Image.fromarray(renderer.render()).save(out/'overview.png')
        for side, prefix, azimuth in [('left','lh',140),('right','rh',-140)]:
            bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, f'{prefix}_hand_base_link')
            camera.lookat[:] = scene.data.xpos[bid] + scene.data.xmat[bid].reshape(3,3) @ [0,0,0.08]
            camera.distance, camera.azimuth, camera.elevation = 0.45, azimuth, -15
            renderer.update_scene(scene.data,camera=camera)
            Image.fromarray(renderer.render()).save(out/f'{side}_hand.png')
    cfg = scene.metadata['config']['cameras']
    enabled = cfg.get('enabled', ['head', 'left_wrist', 'right_wrist'])
    with mujoco.Renderer(scene.model,height=cfg['height'],width=cfg['width']) as renderer:
        for name in [f'{side}_preview' if side != 'head' else 'head_preview' for side in enabled]:
            renderer.update_scene(scene.data,camera=name)
            Image.fromarray(renderer.render()).save(out/f'{name}.png')


def smoke(scene, out, seconds):
    initial = scene.data.xpos[scene.bottle_body].copy()
    initial_penetrations = scene.penetration_report()
    records = []
    sample_dt = 1/scene.metadata['config']['simulation']['contact_rate_hz']
    for _ in range(max(1, round(seconds/sample_dt))):
        scene.step(sample_dt)
        records.append({'time': float(scene.data.time), 'bottle_pos': scene.data.xpos[scene.bottle_body].tolist(), **scene.contacts()})
    bottle_pos = scene.data.xpos[scene.bottle_body].copy()
    cfg = scene.metadata['config']
    expected_z = cfg['table']['top_z'] + cfg['bottle']['height']/2
    warnings = {mujoco.mjtWarning(i).name: int(w.number) for i,w in enumerate(scene.data.warning) if w.number}
    report = {
        'phase': 'environment_only', 'completed_handover_demonstrations': 0,
        'mujoco_version': mujoco.__version__, 'nu': scene.model.nu, 'nq': scene.model.nq, 'nv': scene.model.nv,
        'simulation_time': float(scene.data.time), 'bottle_initial_pos': initial.tolist(), 'bottle_final_pos': bottle_pos.tolist(),
        'bottle_expected_rest_z': expected_z, 'bottle_xy_drift_m': float(np.linalg.norm(bottle_pos[:2]-initial[:2])),
        'bottle_up_z': float(scene.data.xmat[scene.bottle_body].reshape(3,3)[2,2]),
        'mimic_max_error_rad': scene.mimic_error(), 'initial_penetrations_over_2mm': initial_penetrations,
        'final_penetrations_over_2mm': scene.penetration_report(), 'warnings': warnings,
        'last_contacts': scene.contacts(),
    }
    report['passed'] = bool(np.isfinite(scene.data.qpos).all() and abs(bottle_pos[2]-expected_z)<0.005 and report['bottle_xy_drift_m']<0.01 and report['bottle_up_z']>0.98 and report['mimic_max_error_rad']<0.03 and not warnings and not initial_penetrations and not report['final_penetrations_over_2mm'])
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'contact_preview.jsonl').open('w') as stream:
        for item in records:
            stream.write(json.dumps(item)+'\n')
    return report


def motion_check(scene, out):
    """Isolated small motions for integration QA; never labelled as task demonstrations."""
    scene.reset()
    home = scene.get_action()
    max_error = 0.0
    for t in np.linspace(0, 4, 401):
        action = home.copy()
        # Raise each forearm slightly and partially flex the independent finger channels.
        action[3] -= 0.08*np.sin(np.pi*t/4)**2
        action[8] -= 0.08*np.sin(np.pi*t/4)**2
        action[10:] = 0.2*np.sin(np.pi*t/4)**2
        scene.set_action(action)
        scene.step(0.01)
        max_error = max(max_error,scene.mimic_error())
    result = {'test':'small_air_motion_only','handover_demonstration':False,'max_mimic_error_rad':max_error,'warnings':[int(w.number) for w in scene.data.warning], 'final_penetrations_over_2mm':scene.penetration_report()}
    result['passed'] = bool(max_error < 0.03 and not any(result['warnings']) and not result['final_penetrations_over_2mm'])
    (out/'motion_check.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description='R1 + dual O6 MuJoCo environment preparation')
    parser.add_argument('command', choices=['build','check','render','view','motion-check'])
    parser.add_argument('--config',type=Path,default=ROOT/'configs/scene.yaml')
    parser.add_argument('--output',type=Path,default=output_folder())
    parser.add_argument('--seconds',type=float,default=5)
    args = parser.parse_args()
    if args.command == 'check' and args.seconds < 1:
        parser.error('Static physics check requires at least 1 second')
    args.output.mkdir(parents=True,exist_ok=True)
    path, _ = build(args.config,args.output/'generated')
    print(f'Scene: {path}',flush=True)
    if args.command == 'build':
        return
    scene = Scene(path)
    if args.command == 'check':
        result = smoke(scene,args.output,args.seconds)
        print(json.dumps(result,indent=2))
        if not result['passed']:
            raise SystemExit(1)
    elif args.command == 'motion-check':
        result = motion_check(scene,args.output)
        print(json.dumps(result,indent=2))
        if not result['passed']:
            raise SystemExit(1)
    elif args.command == 'render':
        scene.step(0.2)
        render(scene,args.output)
        print(f'Preview images: {args.output}')
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(scene.model,scene.data) as viewer:
            viewer.cam.lookat[:] = [0.3,0,0.95]
            viewer.cam.distance,viewer.cam.azimuth,viewer.cam.elevation = 2.35,135,-18
            while viewer.is_running():
                start=time.monotonic()
                mujoco.mj_step(scene.model,scene.data)
                viewer.sync()
                time.sleep(max(0,scene.model.opt.timestep-(time.monotonic()-start)))


if __name__ == '__main__':
    main()
