"""Task 002: a simulation-only teacher with explicit stage gates and retained failures.

The bottle is a free dynamic body throughout. Only robot actuator targets change
after reset. Object ground truth is privileged teacher/evaluation information.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import mujoco
import numpy as np
import yaml

from .kinematics import ArmIK
from .recording import bottle_visibility, render_recording
from .runtime import Scene
from .scene import ROOT, build


class StageFailure(RuntimeError):
    pass


def smooth(u):
    return 3*u*u-2*u*u*u


class Teacher:
    def __init__(self, scene, cfg, out):
        self.scene, self.cfg, self.out = scene, cfg, Path(out)
        self.m, self.d = scene.model, scene.data
        self.action = scene.get_action()
        self.iks = {side: ArmIK(scene, side, cfg['grasp'][side+'_offset_in_hand'])
                    for side in ['left', 'right']}
        self.arm_dofs = np.array([self.m.jnt_dofadr[j] for j in scene.joint_ids[:10]])
        self.gains = self.m.actuator_gainprm[scene.actuator_ids[:10], 0]
        self.stage = 'initial'
        self.rows, self.checks, self.path_targets = [], [], []
        self.max_penetration = 0.
        self.worst_contact = None
        self.max_mimic_error = 0.
        self.dt = float(cfg['control_dt'])
        self.substeps = round(self.dt/self.m.opt.timestep)
        if abs(self.substeps*self.m.opt.timestep-self.dt) > 1e-9:
            raise ValueError('control_dt must be a multiple of physics timestep')
        self.record()

    @property
    def bottle(self):
        return self.d.xpos[self.scene.bottle_body].copy()

    @property
    def bottle_axis(self):
        return self.d.xmat[self.scene.bottle_body].reshape(3, 3)[:, 2].copy()

    def hand_pose(self, side):
        bid = self.iks[side].body
        return self.d.xpos[bid].copy(), self.d.xmat[bid].reshape(3, 3).copy()

    def anchor(self, side, offset=None):
        p, r = self.hand_pose(side)
        return p+r@(self.iks[side].offset if offset is None else offset)

    def contact_metrics(self):
        contact = self.scene.contacts()
        forces = np.asarray(contact['hand_normal_force_N'])
        table = sum(c['normal_force_N'] for c in contact['contacts'] if c['other_geom'] == 'table_top')
        bands = {}
        for side, prefix in [('left', 'lh_'), ('right', 'rh_')]:
            bands[side] = {}
            for finger in ['thumb', 'index', 'middle']:
                records = [c for c in contact['contacts'] if c['other_body'].startswith(prefix)
                           and finger in c['other_body'] and c['normal_force_N'] > .001]
                weights = [c['normal_force_N'] for c in records]
                bands[side][finger] = (float(np.average([c['position_bottle_m'][2] for c in records],
                                                       weights=weights)) if records else None)
        return contact, forces, table, bands

    def record(self):
        contact, forces, table, bands = self.contact_metrics()
        self.rows.append({'time': float(self.d.time), 'stage': self.stage,
                          'qpos': self.d.qpos.copy(), 'qvel': self.d.qvel.copy(),
                          'action': self.action.copy(), 'ctrl': self.d.ctrl.copy(),
                          'bottle_pos': self.bottle, 'bottle_up_z': float(self.bottle_axis[2]),
                          'hand_normal_force_N': forces, 'table_normal_force_N': table,
                          'contact_band_z_m': bands, 'contacts': contact['contacts']})

    def tick(self):
        self.scene.set_action(self.action)
        # Model-based arm bias feedforward acts through the original bounded actuators.
        # Actual compensated ctrl and requested targets are both recorded.
        for k, aid in enumerate(self.scene.actuator_ids[:10]):
            value = self.d.ctrl[aid]+self.d.qfrc_bias[self.arm_dofs[k]]/self.gains[k]
            self.d.ctrl[aid] = np.clip(value, *self.m.actuator_ctrlrange[aid])
        try:
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
                if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():
                    raise StageFailure('Non-finite physics state')
                # mj_step leaves position-dependent fields at the pre-integration state.
                mujoco.mj_forward(self.m, self.d)
                for c in self.d.contact[:self.d.ncon]:
                    depth = max(0., float(-c.dist))
                    if depth > self.max_penetration:
                        self.max_penetration = depth
                        self.worst_contact = {'time': float(self.d.time), 'stage': self.stage,
                                              'geoms': [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, int(g))
                                                        for g in [c.geom1, c.geom2]], 'depth_m': depth}
                    if depth > self.cfg['validation']['max_penetration_m']:
                        raise StageFailure(f'Penetration exceeded limit: {self.worst_contact}')
                self.max_mimic_error = max(self.max_mimic_error, self.scene.mimic_error())
                if any(w.number for w in self.d.warning):
                    raise StageFailure('MuJoCo numeric warning; retained for diagnosis')
                if self.max_mimic_error > .03:
                    raise StageFailure('O6 coupling error exceeded 0.03 rad')
        finally:
            self.record()

    def hold(self, seconds, stage):
        self.stage = stage
        start = len(self.rows)
        for _ in range(round(seconds/self.dt)):
            self.tick()
        return self.rows[start:]

    def grip(self, side, values, seconds, stage):
        self.stage = stage
        sl = slice(10, 16) if side == 'left' else slice(16, 22)
        start = self.action[sl].copy()
        n = max(1, round(seconds/self.dt))
        for k in range(1, n+1):
            self.action[sl] = start+(np.asarray(values)-start)*smooth(k/n)
            self.tick()

    def move(self, side, target, seconds, stage, offset=None, axis=None, track=None):
        self.stage = stage
        ik = self.iks[side]
        start = self.anchor(side, offset)
        _, rotation = self.hand_pose(side)
        axis0 = rotation[:, 1].copy()
        axis1 = ik.axis if axis is None else np.asarray(axis)
        seed = self.action[ik.indices].copy()
        n = max(1, round(seconds/self.dt))
        for k in range(1, n+1):
            u = smooth(k/n)
            point = start+(np.asarray(target)-start)*u if track is None else np.asarray(track(u))
            direction = axis0+(axis1-axis0)*u
            seed = ik.solve(point, seed=seed, offset=offset, axis=direction)
            self.action[ik.indices] = seed
            self.path_targets.append({'time': float(self.d.time), 'stage': stage, 'side': side,
                                      'point': point.tolist(), 'hand_y_axis': (direction/np.linalg.norm(direction)).tolist(),
                                      'q_target': seed.tolist()})
            self.tick()

    def require(self, name, passed, **metrics):
        check = {'name': name, 'time': float(self.d.time), 'passed': bool(passed), **metrics}
        self.checks.append(check)
        print(json.dumps(check), flush=True)
        if not passed:
            raise StageFailure(name)

    def check_grip(self, side, name):
        _, forces, _, bands = self.contact_metrics()
        index = 0 if side == 'left' else 1
        minimum = self.cfg['validation']['minimum_finger_force_N']
        unwanted = self.cfg['validation']['unwanted_finger_force_N']
        zs = list(bands[side].values())
        height = self.scene.metadata['config']['bottle']['height']
        in_band = all(z is not None and (-.002 <= z <= height/2+.002 if side == 'left'
                                        else -height/2-.002 <= z <= .002) for z in zs)
        self.require(name, np.all(forces[index, 1:4] > minimum) and
                     np.all(forces[index, 4:] < unwanted) and in_band,
                     forces_N=forces[index].tolist(), finger_contact_band_z_m=bands[side],
                     desired_band='upper' if side == 'left' else 'lower',
                     palm_contact_N=float(forces[index, 0]))

    def run(self):
        cfg, g, val = self.cfg, self.cfg['grasp'], self.cfg['validation']
        self.hold(.6, 'settle_initial')
        visibility = bottle_visibility(self.scene, self.out/'head_preview.png')
        (self.out/'visibility_after.json').write_text(json.dumps(visibility, indent=2)+'\n')
        self.require('initial_head_visibility', visibility['visible_fraction'] >= val['initial_visibility_min'], **visibility)
        initial = self.bottle
        upper = initial+[0, 0, g['upper_band_z']]
        self.move('left', upper+[0, 0, g['left_pregrasp_above']], .8, 'left_above_bottle')
        self.move('left', upper, 2., 'left_approach_upper')
        self.grip('left', g['closed'], 1.2, 'left_close_three_fingers')
        self.hold(.3, 'left_grip_settle')
        self.check_grip('left', 'left_upper_three_finger_grip')
        self.move('left', upper+[0, 0, cfg['handover']['lift_height']], 1.6, 'left_lift')
        self.hold(.3, 'left_lift_hold')
        _, _, table, _ = self.contact_metrics()
        self.require('left_lift_clear_table', self.bottle[2]-initial[2] > .04 and table < .05,
                     height_gain_m=float(self.bottle[2]-initial[2]), table_force_N=table)
        self.check_grip('left', 'left_lift_grip')
        destination = np.asarray(cfg['handover']['bottle_center'])
        self.move('left', destination+[0, 0, g['upper_band_z']], 2.5, 'left_carry_to_handover')
        self.hold(.25, 'left_handover_hold')
        self.check_grip('left', 'left_upper_at_handover')
        # Align the receiving hand to the measured object axis; ground truth is teacher-only.
        axis = -self.bottle_axis
        bottom = g['lower_band_z']
        pre = self.bottle+self.bottle_axis*bottom+[0, 0, -g['right_approach_below']]
        self.move('right', pre, .7, 'right_pregrasp', axis=axis)
        self.move('right', pre, 1.5, 'right_approach_lower', axis=axis,
                  track=lambda u: self.bottle+self.bottle_axis*bottom+[0, 0, -g['right_approach_below']*(1-u)])
        self.grip('right', g['closed'], 1.2, 'right_close_three_fingers')
        self.hold(.3, 'both_hands_grip')
        self.check_grip('right', 'right_lower_three_finger_grip')
        self.grip('left', g['open'], 1.2, 'left_gradual_release')
        self.move('left', self.anchor('left')+[0, .07, .09], 1.4, 'left_withdraw')
        start = self.bottle
        rows = self.hold(val['independent_hold_seconds'], 'right_independent_hold')
        forces = np.array([r['hand_normal_force_N'] for r in rows])
        drift = max(np.linalg.norm(r['bottle_pos']-start) for r in rows)
        self.require('right_independent_support', drift < val['max_hold_drift_m'] and
                     forces[:, 0].sum(axis=1).max() < .05 and
                     min(r['bottle_pos'][2]-initial[2] for r in rows) > .06 and
                     max(r['table_normal_force_N'] for r in rows) < .05,
                     drift_m=float(drift), max_left_force_N=float(forces[:, 0].sum(axis=1).max()))
        self.check_grip('right', 'right_lower_after_left_withdraw')
        # Capture the actual rigid grasp offset, rather than assuming an unslipped ideal grasp.
        p, rotation = self.hand_pose('right')
        center_offset = rotation.T@(self.bottle-p)
        self.move('right', self.bottle, 1., 'right_align_upright', offset=center_offset)
        self.require('bottle_upright_before_place', self.bottle_axis[2] > val['minimum_upright_z'],
                     bottle_up_z=float(self.bottle_axis[2]))
        top = self.scene.metadata['config']['table']['top_z']
        h = self.scene.metadata['config']['bottle']['height']
        target = np.r_[cfg['place']['xy'], top+h/2+.004]
        _, rotation = self.hand_pose('right')
        tilt = cfg['place']['forward_tilt_rad']
        place_axis = -np.array([0., 0., 1.])*np.cos(tilt)-rotation[:, 2]*np.sin(tilt)
        self.move('right', target, 3., 'right_lower_to_table', offset=center_offset, axis=place_axis)
        # Descend slowly until real table reaction appears; never release in mid-air.
        self.stage = 'right_seek_table_support'
        axis_now = self.hand_pose('right')[1][:, 1]
        for _ in range(round(cfg['place']['support_timeout']/self.dt)):
            _, _, table, _ = self.contact_metrics()
            if table > .4*self.scene.metadata['config']['bottle']['mass']*9.81:
                break
            target = target-[0, 0, .005*self.dt]
            self.action[5:10] = self.iks['right'].solve(target, self.action[5:10], axis=axis_now, offset=center_offset)
            self.tick()
        self.hold(.3, 'table_support_settle')
        _, _, table, _ = self.contact_metrics()
        self.require('table_support_before_right_release', table > .4*self.scene.metadata['config']['bottle']['mass']*9.81
                     and self.bottle_axis[2] > val['minimum_upright_z'],
                     table_normal_force_N=table, bottle_up_z=float(self.bottle_axis[2]))
        self.grip('right', g['release'], 1.5, 'right_gradual_release')
        _, rotation = self.hand_pose('right')
        self.move('right', self.anchor('right')-rotation[:, 2]*.08+[0, 0, .04],
                  1.6, 'right_withdraw', axis=rotation[:, 1])
        rows = self.hold(2., 'final_settle_hands_clear')
        xy = np.array([r['bottle_pos'][:2] for r in rows])
        drift = np.max(np.linalg.norm(xy-xy[0], axis=1))
        max_hand = max(r['hand_normal_force_N'].sum() for r in rows)
        radius = self.scene.metadata['bottle_radius_m']
        front = self.scene.metadata['table_front_x']
        table_cfg = self.scene.metadata['config']['table']
        x, y, z = self.bottle
        inside = front+radius < x < front+table_cfg['length_x']-radius and abs(y)+radius < table_cfg['width_y']/2
        self.require('final_upright_unsupported_by_hands', inside and
                     min(r['bottle_up_z'] for r in rows) > .98 and drift < val['max_final_xy_drift_m'] and
                     abs(z-(top+h/2)) < .005 and max_hand < .05 and
                     min(r['table_normal_force_N'] for r in rows) > .8*self.scene.metadata['config']['bottle']['mass']*9.81,
                     final_bottle_pos=self.bottle.tolist(), xy_drift_m=float(drift), max_hand_force_N=float(max_hand))
        unwanted_peak = float(np.max([r['hand_normal_force_N'][:, 4:].max() for r in self.rows]))
        palm_peak = float(np.max([r['hand_normal_force_N'][:, 0].max() for r in self.rows]))
        self.require('three_fingers_only_over_recorded_run', unwanted_peak < val['unwanted_finger_force_N']
                     and palm_peak < val['unwanted_finger_force_N'],
                     unwanted_finger_peak_N=unwanted_peak, palm_peak_N=palm_peak, sample_rate_hz=1/self.dt)

    def save(self, passed, failure=None):
        fields = ['time', 'stage', 'qpos', 'qvel', 'action', 'ctrl', 'bottle_pos', 'bottle_up_z',
                  'hand_normal_force_N', 'table_normal_force_N']
        np.savez_compressed(self.out/'trajectory.npz', **{key: np.asarray([r[key] for r in self.rows]) for key in fields})
        with (self.out/'contacts.jsonl').open('w') as stream:
            for row in self.rows:
                stream.write(json.dumps({k: row[k] for k in ['time', 'stage', 'contact_band_z_m', 'contacts']})+'\n')
        (self.out/'ik_targets.json').write_text(json.dumps(self.path_targets, indent=2)+'\n')
        warnings = {mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(self.d.warning) if w.number}
        result = {'task': '002_scripted_contact_handover', 'physics_passed': bool(passed),
                  'human_accepted': False, 'dataset_eligible': False, 'ACT_training_started': False,
                  'failure': failure, 'last_stage': self.stage, 'simulation_seconds': float(self.d.time),
                  'checks': self.checks, 'max_penetration_m': self.max_penetration,
                  'worst_contact': self.worst_contact, 'max_mimic_error_rad': self.max_mimic_error,
                  'numeric_warnings': warnings, 'camera_calibration': 'UNVERIFIED_PREVIEW_ONLY',
                  'mount_calibration': 'PROVISIONAL', 'teacher_uses_object_ground_truth': True,
                  'tactile_type': 'simulated_contact_normal_force_N_not_O6_pressure',
                  'arm_control': 'bounded position actuators with model bias feedforward',
                  'simulator_version': mujoco.__version__, 'noslip_iterations': self.m.opt.noslip_iterations,
                  'python_version': sys.version.split()[0], 'numpy_version': np.__version__,
                  'trajectory_sha256': hashlib.sha256((self.out/'trajectory.npz').read_bytes()).hexdigest(),
                  'human_review_focus': ['actual grip shape', 'left upper / right lower contact',
                     'no hand/table interference', 'no excessive squeezing', 'stable release',
                     'uncalibrated camera and mount assumptions'],
                  'note': 'Physics pass requires subsequent human video review; this is not an ACT dataset.'}
        (self.out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        return result


def prepare(scene_config, cfg, out):
    """Resolve robot home before reset, preserve measured bottle position and camera pose."""
    base, _ = build(scene_config, out/'baseline_scene')
    baseline = Scene(base)
    before = bottle_visibility(baseline, out/'head_preview_before.png')
    (out/'visibility_before.json').write_text(json.dumps(before, indent=2)+'\n')
    config = deepcopy(baseline.metadata['config'])
    bottle = np.array(baseline.metadata['bottle_initial_pos'])
    bottle[2] -= config['bottle']['spawn_clearance']
    g = cfg['grasp']
    left = ArmIK(baseline, 'left', g['left_offset_in_hand'])
    right = ArmIK(baseline, 'right', g['right_offset_in_hand'])
    initial_left = bottle+[0, 0, g['upper_band_z']]+np.asarray(g['left_clearance'])
    config['robot']['home_left'] = left.solve(initial_left).tolist()
    config['robot']['home_right'] = right.solve(g['right_park_anchor']).tolist()
    config['hands']['home_left'] = g['open']
    config['hands']['home_right'] = g['open']
    config['simulation']['noslip_iterations'] = cfg['noslip_iterations']
    config['task']['stage'] = 'scripted_handover_review'
    resolved = out/'resolved_scene.yaml'
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    path, _ = build(resolved, out/'generated')
    scene = Scene(path)
    if scene.penetration_report():
        raise StageFailure(f'Initial home collisions: {scene.penetration_report()}')
    return scene


def main():
    parser = argparse.ArgumentParser(description='Task 002: simulation-only scripted handover and video review')
    parser.add_argument('--scene-config', type=Path, default=ROOT/'configs/scene.yaml')
    parser.add_argument('--task-config', type=Path, default=ROOT/'configs/task2.yaml')
    parser.add_argument('--output', type=Path, default=Path(os.environ.get('R1_OUTPUT_DIR', ROOT/'outputs/phase2')))
    parser.add_argument('--physics-only', action='store_true', help='Diagnostic run only; videos remain required for delivery')
    parser.add_argument('--replay', type=Path, help='Render an existing saved run without changing its result or rerunning physics')
    parser.add_argument('--video-fps', type=int)
    args = parser.parse_args()
    if args.replay:
        out = args.replay.resolve()
        cfg = yaml.safe_load((out/'task_config.yaml').read_text())
        video_out = out/'replays'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        render_recording(Scene(out/'generated/scene.xml'), out, cfg['video'], args.video_fps, video_out)
        print(f'Video export: {video_out}', flush=True)
        return
    out = (args.output/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(args.task_config.read_text())
    (out/'task_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = 'unknown', None
    (out/'provenance.json').write_text(json.dumps({'git_commit': commit, 'worktree_dirty': dirty,
        'task_config_sha256': hashlib.sha256(args.task_config.read_bytes()).hexdigest(),
        'scene_config_sha256': hashlib.sha256(args.scene_config.read_bytes()).hexdigest()}, indent=2)+'\n')
    print(f'Run output: {out}', flush=True)
    teacher = None
    passed, failure = False, None
    try:
        scene = prepare(args.scene_config, cfg, out)
        teacher = Teacher(scene, cfg, out)
        teacher.run()
        passed = True
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        (out/'failure.txt').write_text(traceback.format_exc())
        print(failure, flush=True)
    finally:
        if teacher is not None:
            result = teacher.save(passed, failure)
            if not args.physics_only:
                try:
                    render_recording(scene, out, cfg['video'], args.video_fps)
                except Exception:
                    (out/'video_error.txt').write_text(traceback.format_exc())
                    print('Video rendering failed; use --replay with this run directory after fixing backend.', flush=True)
                    raise
            print(json.dumps({'physics_passed': result['physics_passed'], 'output': str(out),
                              'human_review_required': True}), flush=True)
        else:
            (out/'result.json').write_text(json.dumps({'physics_passed': False, 'failure': failure,
                'last_stage': 'preparation', 'human_accepted': False, 'dataset_eligible': False}, indent=2)+'\n')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
