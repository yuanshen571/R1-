"""Revised task 002: left five-finger pick, short robot-right move and placement.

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
import yaml

from .handover import StageFailure, Teacher
from .kinematics import ArmIK
from .recording import bottle_visibility, render_recording
from .runtime import Scene
from .scene import ROOT, build

FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']


class LeftPickTeacher(Teacher):
    def __init__(self, scene, cfg, out):
        super().__init__(scene, cfg, out)
        self.iks['left'].axis = np.asarray(cfg['grasp']['upright_hand_y_axis'], dtype=float)
        self.start_bottle = self.bottle.copy()
        self.nominal_bottle = np.asarray(scene.metadata['bottle_initial_pos']).copy()
        self.nominal_bottle[2] -= scene.metadata['config']['bottle']['spawn_clearance']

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
        right = high+[0, -motion['rightward_distance'], 0]
        self.move('left', right, 2., 'carry_robot_right_5cm', offset=center_offset, axis=motion['carry_hand_y_axis'])
        self.hold(.5, 'rightward_position_hold')
        displacement = self.bottle-carry_start
        self.require('robot_rightward_motion', abs(displacement[1]+motion['rightward_distance']) < val['rightward_tolerance_m']
                     and abs(displacement[0]) < .02 and self.bottom_clearance() > .01 and
                     self.bottle_axis[2] > val['minimum_upright_z'],
                     displacement_world_m=displacement.tolist(), direction='robot-right = world -Y',
                     bottle_bottom_clearance_m=self.bottom_clearance())
        self.check_five_grip('five_fingers_support_rightward_bottle')
        top = self.scene.metadata['config']['table']['top_z']
        height = self.scene.metadata['config']['bottle']['height']
        target = right.copy()
        target[2] = top+height/2+.002
        self.move('left', target, 2., 'left_lower_to_table', offset=center_offset)
        self.stage = 'seek_table_support'
        for _ in range(round(motion['support_timeout']/self.dt)):
            _, _, table, _ = self.contact_metrics()
            if table > .4*self.scene.metadata['config']['bottle']['mass']*9.81:
                break
            target = target-[0, 0, .005*self.dt]
            self.action[:5] = self.iks['left'].solve(target, self.action[:5], offset=center_offset)
            self.tick()
        self.hold(.3, 'table_support_hold')
        _, _, table, _ = self.contact_metrics()
        self.require('table_support_before_release', table > .4*self.scene.metadata['config']['bottle']['mass']*9.81
                     and self.bottle_axis[2] > .98, table_force_N=table, bottle_up_z=float(self.bottle_axis[2]))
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
        final_error = float(np.linalg.norm(self.bottle[:2]-right[:2]))
        self.require('final_upright_placement_without_hand_support', inside and
                     min(row['bottle_up_z'] for row in final) > .98 and hands < .05 and
                     abs(z-(top+height/2)) < .005 and drift < val['max_final_xy_drift_m'] and
                     final_error < val['final_target_tolerance_m'] and
                     min(row['table_normal_force_N'] for row in final) > .8*self.scene.metadata['config']['bottle']['mass']*9.81,
                     final_bottle_pos=self.bottle.tolist(), final_xy_target_error_m=final_error,
                     final_xy_drift_m=drift, max_hand_force_N=float(hands),
                     total_robot_right_displacement_m=float(self.start_bottle[1]-y))
        actions = np.asarray([row['action'] for row in self.rows])
        unused = np.r_[np.arange(5, 10), np.arange(16, 22)]
        right_change = float(np.max(np.ptp(actions[:, unused], axis=0)))
        right_force = float(max(row['hand_normal_force_N'][1].sum() for row in self.rows))
        self.require('right_arm_and_hand_unused', right_change < 1e-12 and right_force < .05,
                     right_target_change=right_change, right_bottle_contact_peak_N=right_force)

    def save(self, passed, failure=None):
        result = super().save(passed, failure)
        result.update(task=self.cfg['task_id'], task_revision='single_left_hand_five_finger',
                      right_hand_participates=False, initial_bottle_on_midline=True,
                      requested_rightward_distance_m=self.cfg['motion']['rightward_distance'],
                      grip_orientation='left thumb/index side above ring/pinky side',
                      human_review_focus=['thumb/index above ring/pinky', 'all five fingers contact',
                       'natural side grasp', 'lift and robot-right movement', 'stable placement',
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
    parser = argparse.ArgumentParser(description='Revised task 002: left five-finger pick and move robot-right 5 cm')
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
