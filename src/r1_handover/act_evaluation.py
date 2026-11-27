"""Evaluation-only physics metrics. This module never selects policy actions."""
import mujoco
import numpy as np
from .task_motion import lateral_motion

UNUSED = np.r_[np.arange(5, 10), np.arange(16, 22)]


class Evaluator:
    """Phase-independent events; never changes physics or action targets."""
    def __init__(self, scene, task):
        self.scene, self.task = scene, task
        self.carry_direction, self.carry_dy, self.carry_tolerance = lateral_motion(task)
        self.carry_event = f'carried_robot_{self.carry_direction}'
        self.initial = scene.data.xpos[scene.bottle_body].copy()
        self.initial[2] -= scene.metadata['config']['bottle']['spawn_clearance']
        self.events = {}
        self.counts = {}
        self.history = []  # transient metrics, no tactile observation series serialized
        self.initial_right = scene.get_action()[UNUSED].copy()
        self.max_right_change, self.max_right_force = 0., 0.

    def event(self, name, condition, dt, minimum=.2):
        if name in self.events:
            return
        self.counts[name] = self.counts.get(name, 0.)+dt if condition else 0.
        if self.counts[name] >= minimum-1e-8:
            self.events[name] = float(self.scene.data.time)

    def observe(self, action, dt):
        s, task = self.scene, self.task
        p = s.data.xpos[s.bottle_body].copy()
        axis = s.data.xmat[s.bottle_body].reshape(3, 3)[:, 2]
        bottle = s.metadata['config']['bottle']; table_cfg = s.metadata['config']['table']
        extent = bottle['height']/2*abs(axis[2])+s.metadata['bottle_radius_m']*np.sqrt(max(0., 1-axis[2]**2))
        clearance = p[2]-extent-table_cfg['top_z']
        contact = s.contacts(); forces = np.asarray(contact['hand_normal_force_N'])
        table = sum(c['normal_force_N'] for c in contact['contacts'] if c['other_geom'] == 'table_top')
        points = []
        for finger in ['thumb', 'index', 'middle', 'ring', 'pinky']:
            rows = [c for c in contact['contacts'] if c['other_body'].startswith('lh_')
                    and finger in c['other_body'] and c['normal_force_N'] > .001]
            points.append(np.average([c['position_bottle_m'] for c in rows], axis=0,
                                    weights=[c['normal_force_N'] for c in rows]) if rows else None)
        five = False
        if all(v is not None for v in points) and np.all(forces[0, 1:] > task['validation']['minimum_finger_force_N']):
            four = np.average(points[1:], axis=0, weights=forces[0, 2:])
            denominator = np.linalg.norm(points[0][:2])*np.linalg.norm(four[:2])
            five = bool(points[1][2] > points[4][2]+.025 and denominator > 1e-12
                        and np.dot(points[0][:2], four[:2])/denominator < -.5)
        self.event('five_finger_grasp', five, dt)
        lifted = (five and p[2]-self.initial[2] > .025 and clearance > .015
                  and table < .05 and axis[2] > task['validation']['minimum_upright_z'])
        self.event('lifted_with_five_finger_support', 'five_finger_grasp' in self.events and lifted, dt)
        target = self.initial[:2]+[0., self.carry_dy]
        moved = abs(p[1]-target[1]) < self.carry_tolerance and abs(p[0]-target[0]) < .02
        self.event(self.carry_event, 'lifted_with_five_finger_support' in self.events
                   and five and moved and clearance > .01 and axis[2] > task['validation']['minimum_upright_z'], dt)
        self.event('table_support_after_carry', self.carry_event in self.events and table > .4*bottle['mass']*9.81
                   and axis[2] > .98, dt, .1)
        radius, front = s.metadata['bottle_radius_m'], s.metadata['table_front_x']
        inside = front+radius < p[0] < front+table_cfg['length_x']-radius and abs(p[1])+radius < table_cfg['width_y']/2
        palm = mujoco.mj_name2id(s.model, mujoco.mjtObj.mjOBJ_BODY, 'left_o6_mount')
        away = np.linalg.norm(s.data.xpos[palm]-p) > .14
        stable = bool(inside and axis[2] > .98 and abs(p[2]-(table_cfg['top_z']+bottle['height']/2)) < .005
                      and np.linalg.norm(p[:2]-target) < task['validation']['final_target_tolerance_m']
                      and forces.sum() < .05 and table > .8*bottle['mass']*9.81
                      and np.max(action[10:16]) < .1 and away)
        self.history.append({'time': float(s.data.time), 'position': p, 'stable': stable,
                             'clearance': float(clearance)})
        self.max_right_change = max(self.max_right_change, float(np.max(np.abs(action[UNUSED]-self.initial_right))))
        self.max_right_force = max(self.max_right_force, float(forces[1].sum()))

    def summary(self, duration):
        tail = [r for r in self.history if r['time'] > duration-2.-1e-8]
        # Require a full final 2 s, rather than labelling an early failure's short tail stable.
        full_tail = len(tail) >= 100 and tail[-1]['time'] >= duration-1e-8
        drift = float(max(np.linalg.norm(r['position'][:2]-tail[0]['position'][:2]) for r in tail)) if tail else None
        placed = bool(full_tail and all(r['stable'] for r in tail)
                      and drift < self.task['validation']['max_final_xy_drift_m'])
        names = ['five_finger_grasp', 'lifted_with_five_finger_support', self.carry_event, 'table_support_after_carry']
        checks = [{'name': n, 'passed': n in self.events, 'time': self.events.get(n)} for n in names]
        checks += [{'name': 'final_2s_stable_released_withdrawn', 'passed': placed, 'time': float(self.scene.data.time)},
                   {'name': 'right_arm_and_hand_unused', 'passed': self.max_right_change < 1e-12 and self.max_right_force < .05,
                    'time': float(self.scene.data.time)}]
        return {'checks': checks, 'task_success': all(c['passed'] for c in checks),
                'carry_direction': f'robot_{self.carry_direction}', 'target_world_y_displacement_m': self.carry_dy,
                'final_xy_drift_m': drift, 'initial_bottle_position_evaluation_only': self.initial.tolist(),
                'final_bottle_position_evaluation_only': self.history[-1]['position'].tolist() if self.history else None,
                'max_bottom_clearance_m': max((r['clearance'] for r in self.history), default=0.),
                'max_right_target_change': self.max_right_change,
                'criteria': 'stage-independent events; 0.2 s sustained grip/lift/carry, 0.1 s table support, final 2 s stable; same geometric/force tolerances as teacher',
                'withdrawal_criterion': 'left mount to bottle center > 0.14 m, evaluation assumption'}
