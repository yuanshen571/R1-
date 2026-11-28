"""Revised task 002: left five-finger pick, short robot-left move and placement.

The old two-hand task is retained as history. This teacher changes only left-arm
and left-hand action targets. Bottle ground truth is teacher/evaluation data.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np
import mujoco
import yaml

from .handover import StageFailure, Teacher
from .kinematics import ArmIK
from .recording import bottle_visibility, render_recording
from .runtime import Scene
from .scene import ROOT, build
from .task_motion import lateral_motion

FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']


class LeftPickTeacher(Teacher):
    def __init__(self, scene, cfg, out):
        super().__init__(scene, cfg, out)
        self.iks['left'].axis = np.asarray(cfg['grasp']['upright_hand_y_axis'], dtype=float)
        self.start_bottle = self.bottle.copy()
        self.nominal_bottle = np.asarray(scene.metadata['bottle_initial_pos']).copy()
        self.nominal_bottle[2] -= scene.metadata['config']['bottle']['spawn_clearance']
        self.carry_direction, self.carry_dy, self.carry_tolerance = lateral_motion(cfg)

    def five_contact_points(self):
        contacts = self.scene.contacts()['contacts']
        points = {}
        for finger in FINGERS:
            rows = [c for c in contacts if c['other_body'].startswith('lh_')
                    and finger in c['other_body'] and c['normal_force_N'] > .001]
            points[finger] = (np.average([c['position_bottle_m'] for c in rows], axis=0,
                                        weights=[c['normal_force_N'] for c in rows]) if rows else None)
        return points

    def check_five_grip(self, name):
        _, forces, _, _ = self.contact_metrics()
        points = self.five_contact_points()
        all_present = all(point is not None for point in points.values())
        # Left anatomical ordering: index side above little-finger side, rather
        # than the old inverted pose. Thumb and four fingers must oppose radially.
        ordered, opposition = False, None
        if all_present:
            ordered = bool(points['index'][2] > points['pinky'][2]+.025)
            four = np.average([points[f] for f in FINGERS[1:]], axis=0,
                              weights=forces[0, 2:6])
            thumb_xy, four_xy = points['thumb'][:2], four[:2]
            denominator = np.linalg.norm(thumb_xy)*np.linalg.norm(four_xy)
            opposition = float(np.dot(thumb_xy, four_xy)/denominator) if denominator > 1e-12 else 0.
        self.require(name, all_present and ordered and opposition < -.5 and
                     np.all(forces[0, 1:] > self.cfg['validation']['minimum_finger_force_N']) and
                     forces[1].sum() < .05,
                     left_forces_N=forces[0].tolist(), right_total_force_N=float(forces[1].sum()),
                     contact_positions_bottle_m={f: p.tolist() if p is not None else None for f, p in points.items()},
                     index_above_pinky=ordered, thumb_four_finger_opposition_cosine=opposition)

    def bottom_clearance(self):
        az = abs(self.bottle_axis[2])
        h = self.scene.metadata['config']['bottle']['height']
        r = self.scene.metadata['bottle_radius_m']
        extent_z = h/2*az+r*np.sqrt(max(0., 1-az*az))
        return float(self.bottle[2]-extent_z-self.scene.metadata['config']['table']['top_z'])

    def run(self):
        g, motion, val = self.cfg['grasp'], self.cfg['motion'], self.cfg['validation']
        self.hold(.6, 'initial_settle')
        visibility = bottle_visibility(self.scene, self.out/'head_preview.png')
        (self.out/'visibility_after.json').write_text(json.dumps(visibility, indent=2)+'\n')
        self.require('initial_head_visibility', visibility['visible_fraction'] >= val['initial_visibility_min'], **visibility)
        self.start_bottle = self.bottle.copy()
        if motion.get('pregrasp_reorientation_s'):
            # The new fixed mount starts palm-up. A Cartesian interpolation of
            # its position AND Y axis to the side grasp leaves the five-axis
            # workspace. Reorient the open hand at the lateral pregrasp first,
            # using continuous joint targets; tick retains every physics gate.
            self.stage = 'left_open_hand_reorient_at_clearance'
            start = self.action[:5].copy()
            point = self.nominal_bottle+np.asarray(g['home_clearance'])
            target = self.iks['left'].solve(point, seed=start,
                                            axis=g['upright_hand_y_axis'])
            from .handover import smooth
            count = max(1, round(motion['pregrasp_reorientation_s']/self.dt))
            for k in range(1, count+1):
                self.action[:5] = start+(target-start)*smooth(k/count)
                self.path_targets.append({'time': float(self.d.time), 'stage': self.stage,
                                          'side': 'left', 'interpolation': 'joint_space',
                                          'q_target': self.action[:5].tolist()})
                self.tick()
        # Approach from robot-left with thumb splayed and all fingers extended;
        # thumb opposition happens only after the hand reaches the bottle.
        self.move('left', self.nominal_bottle, 2., 'left_approach_midline_bottle')
        self.grip('left', g['preshape'], 1., 'thumb_opposition_preshape')
        self.grip('left', g['closed'], 1.5, 'left_close_all_five_fingers')
        self.hold(.3, 'five_finger_grip_hold')
        self.check_five_grip('left_five_finger_grip')
        p, rotation = self.hand_pose('left')
        center_offset = rotation.T@(self.bottle-p)
        high = self.bottle+[0, 0, motion['lift_height']]
        self.move('left', high, 2., 'left_lift', offset=center_offset, axis=motion['lift_hand_y_axis'])
        start = self.bottle.copy()
        held = self.hold(.5, 'left_lift_hold')
        drift = max(np.linalg.norm(row['bottle_pos']-start) for row in held)
        _, _, table, _ = self.contact_metrics()
        self.require('left_lift_free_of_table', self.bottle[2]-self.start_bottle[2] > .025 and
                     self.bottom_clearance() > .015 and self.bottle_axis[2] > val['minimum_upright_z'] and
                     table < .05 and drift < val['max_hold_drift_m'],
                     height_gain_m=float(self.bottle[2]-self.start_bottle[2]),
                     bottle_bottom_clearance_m=self.bottom_clearance(), table_force_N=table, hold_drift_m=float(drift))
        self.check_five_grip('five_fingers_support_lifted_bottle')
        carry_start = self.bottle.copy()
        # The robot-left edge of the 2 cm disk sits at the arm's reach limit for
        # the five-axis wrist: a flat carry at lift height is IK-infeasible there.
        # Lowering the carry point slightly keeps the 5 cm lateral task, the
        # five-finger grip and the bottle clear of the table while restoring a
        # feasible wrist pose (see docs/PREFLIGHT_CARRY_IK_FIX.md).
        drop = float(motion.get('carry_drop_m', 0.0))
        if not 0.0 <= drop < motion['lift_height']:
            raise StageFailure(f'Invalid carry_drop_m {drop}')
        destination = high+[0, self.carry_dy, -drop]
        direction = self.carry_direction
        self.move('left', destination, 2., f'carry_robot_{direction}_{abs(self.carry_dy)*100:g}cm',
                  offset=center_offset, axis=motion['carry_hand_y_axis'])
        self.hold(.5, f'{direction}ward_position_hold')
        displacement = self.bottle-carry_start
        self.require(f'robot_{direction}ward_motion', abs(displacement[1]-self.carry_dy) < self.carry_tolerance
                     and abs(displacement[0]) < .02 and self.bottom_clearance() > .01 and
                     self.bottle_axis[2] > val['minimum_upright_z'],
                     displacement_world_m=displacement.tolist(),
                     direction=f'robot-{direction} = world '+('+Y' if self.carry_dy > 0 else '-Y'),
                     bottle_bottom_clearance_m=self.bottom_clearance())
        self.check_five_grip(f'five_fingers_support_{direction}ward_bottle')
        top = self.scene.metadata['config']['table']['top_z']
        height = self.scene.metadata['config']['bottle']['height']
        target = destination.copy()
        target[2] = top+height/2+.002
        self.move('left', target, 2., 'left_lower_to_table', offset=center_offset)
        self.stage = 'seek_table_support'
        support_since = None
        dwell = motion.get('support_dwell_s', 0.)
        for _ in range(round(motion['support_timeout']/self.dt)):
            _, _, table, _ = self.contact_metrics()
            if table > .4*self.scene.metadata['config']['bottle']['mass']*9.81 and (not dwell or self.bottle_axis[2] > .98):
                if support_since is None:
                    support_since = float(self.d.time)
                self.stage = 'table_support_hold'
                if self.d.time-support_since >= dwell-1e-8:
                    break
            else:
                support_since = None
                self.stage = 'seek_table_support'
                target = target-[0, 0, .005*self.dt]
                self.action[:5] = self.iks['left'].solve(target, self.action[:5], offset=center_offset)
            self.tick()
        if not dwell:  # Preserve the original behavior of saved historical task configs.
            self.hold(.3, 'table_support_hold')
        _, _, table, _ = self.contact_metrics()
        self.require('table_support_before_release', table > .4*self.scene.metadata['config']['bottle']['mass']*9.81
                     and self.bottle_axis[2] > .98 and
                     (not dwell or support_since is not None and self.d.time-support_since >= dwell-1e-8),
                     table_force_N=table, bottle_up_z=float(self.bottle_axis[2]),
                     sustained_support_s=float(self.d.time-support_since) if support_since is not None else 0.)
        self.grip('left', g['open'], 1.5, 'open_all_five_fingers')
        self.move('left', self.anchor('left')+np.asarray(motion['withdraw_delta']), 2., 'left_withdraw_robot_left')
        final = self.hold(2., 'final_bottle_stable_hands_clear')
        xy = np.asarray([row['bottle_pos'][:2] for row in final])
        drift = float(np.max(np.linalg.norm(xy-xy[0], axis=1)))
        hands = max(row['hand_normal_force_N'].sum() for row in final)
        radius = self.scene.metadata['bottle_radius_m']
        front = self.scene.metadata['table_front_x']
        table_cfg = self.scene.metadata['config']['table']
        x, y, z = self.bottle
        inside = front+radius < x < front+table_cfg['length_x']-radius and abs(y)+radius < table_cfg['width_y']/2
        final_error = float(np.linalg.norm(self.bottle[:2]-destination[:2]))
        self.require('final_upright_placement_without_hand_support', inside and
                     min(row['bottle_up_z'] for row in final) > .98 and hands < .05 and
                     abs(z-(top+height/2)) < .005 and drift < val['max_final_xy_drift_m'] and
                     final_error < val['final_target_tolerance_m'] and
                     min(row['table_normal_force_N'] for row in final) > .8*self.scene.metadata['config']['bottle']['mass']*9.81,
                     final_bottle_pos=self.bottle.tolist(), final_xy_target_error_m=final_error,
                     final_xy_drift_m=drift, max_hand_force_N=float(hands),
                     **{f'total_robot_{direction}_displacement_m': float((y-self.start_bottle[1]) *
                                                                 (1 if self.carry_dy > 0 else -1))})
        actions = np.asarray([row['action'] for row in self.rows])
        unused = np.r_[np.arange(5, 10), np.arange(16, 22)]
        right_change = float(np.max(np.ptp(actions[:, unused], axis=0)))
        right_force = float(max(row['hand_normal_force_N'][1].sum() for row in self.rows))
        self.require('right_arm_and_hand_unused', right_change < 1e-12 and right_force < .05,
                     right_target_change=right_change, right_bottle_contact_peak_N=right_force)

    def save(self, passed, failure=None):
        # Current single-hand task keeps contacts transient for physical checks.
        # Save replay state without force/contact observation time series.
        fields = ['time', 'stage', 'qpos', 'qvel', 'action', 'ctrl']
        np.savez_compressed(self.out/'trajectory.npz',
                            **{key: np.asarray([r[key] for r in self.rows]) for key in fields})
        (self.out/'ik_targets.json').write_text(json.dumps(self.path_targets, indent=2)+'\n')
        result = {'physics_passed': bool(passed), 'failure': failure, 'last_stage': self.stage,
                  'human_accepted': False, 'dataset_eligible': False, 'ACT_training_started': False,
                  'simulation_seconds': float(self.d.time), 'checks': self.checks,
                  'max_penetration_m': self.max_penetration, 'worst_contact': self.worst_contact,
                  'max_mimic_error_rad': self.max_mimic_error,
                  'numeric_warnings': {mujoco.mjtWarning(i).name: int(w.number)
                                       for i, w in enumerate(self.d.warning) if w.number},
                  'camera_calibration': 'UNVERIFIED_PREVIEW_ONLY', 'mount_calibration': 'PROVISIONAL',
                  'teacher_uses_object_ground_truth': True, 'saved_observations': 'no tactile/contact series',
                  'simulator_version': mujoco.__version__,
                  'trajectory_sha256': hashlib.sha256((self.out/'trajectory.npz').read_bytes()).hexdigest(),
                  'note': 'Scripted physics check, not trained ACT; human video review required.'}
        result.update(task=self.cfg['task_id'], task_revision='single_left_hand_five_finger',
                      right_hand_participates=False, initial_bottle_on_midline=True,
                      carry_direction=f'robot_{self.carry_direction}',
                      requested_lateral_distance_m=abs(self.carry_dy),
                      target_world_y_displacement_m=self.carry_dy,
                      grip_orientation='left thumb/index side above ring/pinky side',
                      human_review_focus=['thumb/index above ring/pinky', 'all five fingers contact',
                       'natural side grasp', f'lift and robot-{self.carry_direction} movement', 'stable placement',
                       'uncalibrated mount/camera and simplified bottle geometry'])
        (self.out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        return result


def prepare(scene_config, cfg, out):
    out = Path(out)
    config = deepcopy(yaml.safe_load(Path(scene_config).read_text()))
    config['bottle']['y'] = cfg['scene']['bottle_y']
    config['robot']['home_right'] = cfg['scene']['right_arm_home']
    config['simulation']['noslip_iterations'] = cfg['noslip_iterations']
    config['task']['stage'] = 'left_five_finger_pick_place_review'
    config['task']['name'] = cfg['task_id']
    resolved = out/'resolved_scene.yaml'
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    baseline = Scene(build(resolved, out/'baseline_scene')[0])
    before = bottle_visibility(baseline, out/'head_preview_before.png')
    (out/'visibility_before.json').write_text(json.dumps(before, indent=2)+'\n')
    nominal = np.asarray(baseline.metadata['bottle_initial_pos']).copy()
    nominal[2] -= config['bottle']['spawn_clearance']
    ik = ArmIK(baseline, 'left', cfg['grasp']['left_offset_in_hand'])
    if 'fixed_left_home' in cfg['scene']:
        # Collection uses one common home across bottle placements, so the
        # initial joint state does not encode the privileged bottle location.
        config['robot']['home_left'] = list(cfg['scene']['fixed_left_home'])
    else:
        config['robot']['home_left'] = ik.solve(nominal+np.asarray(cfg['grasp']['home_clearance']),
                                               axis=cfg['grasp']['upright_hand_y_axis']).tolist()
    config['hands']['home_left'] = cfg['grasp']['open']
    config['hands']['home_right'] = [0.]*6
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    scene = Scene(build(resolved, out/'generated')[0])
    if scene.penetration_report():
        raise StageFailure(f'Initial home collisions: {scene.penetration_report()}')
    return scene


def main():
    parser = argparse.ArgumentParser(description='Revised task 002: left five-finger pick and move robot-left 5 cm')
    parser.add_argument('--scene-config', type=Path, default=ROOT/'configs/scene.yaml')
    parser.add_argument('--task-config', type=Path, default=ROOT/'configs/task2_left_five_finger.yaml')
    parser.add_argument('--output', type=Path, default=Path(os.environ.get('R1_OUTPUT_DIR', ROOT/'outputs/phase2-left-five-finger')))
    parser.add_argument('--physics-only', action='store_true')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--video-fps', type=int)
    args = parser.parse_args()
    if args.replay:
        out = args.replay.resolve()
        cfg = yaml.safe_load((out/'task_config.yaml').read_text())
        export = out/'replays'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        render_recording(Scene(out/'generated/scene.xml'), out, cfg['video'], args.video_fps, export)
        print(f'Video export: {export}', flush=True)
        return
    out = (args.output/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(args.task_config.read_text())
    (out/'task_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
    (out/'provenance.json').write_text(json.dumps({'git_commit': commit, 'worktree_dirty': dirty,
        'task_config_sha256': hashlib.sha256(args.task_config.read_bytes()).hexdigest(),
        'scene_config_sha256': hashlib.sha256(args.scene_config.read_bytes()).hexdigest()}, indent=2)+'\n')
    print(f'Run output: {out}', flush=True)
    teacher, passed, failure = None, False, None
    try:
        scene = prepare(args.scene_config, cfg, out)
        teacher = LeftPickTeacher(scene, cfg, out)
        teacher.run()
        passed = True
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        (out/'failure.txt').write_text(traceback.format_exc())
        print(failure, flush=True)
    finally:
        if teacher is not None:
            teacher.save(passed, failure)
            if not args.physics_only:
                try:
                    render_recording(scene, out, cfg['video'], args.video_fps)
                except Exception:
                    (out/'video_error.txt').write_text(traceback.format_exc())
                    raise
        else:
            (out/'result.json').write_text(json.dumps({'physics_passed': False, 'failure': failure,
                'last_stage': 'preparation', 'human_accepted': False, 'dataset_eligible': False}, indent=2)+'\n')
    print(json.dumps({'physics_passed': passed, 'output': str(out), 'human_review_required': True}), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
