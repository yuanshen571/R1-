"""Simulation actions and contact features; no network/robot control code."""
import json
from pathlib import Path

import mujoco
import numpy as np

from .scene import FINGERS


class Scene:
    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads(self.path.with_name('scene_metadata.json').read_text())
        self.model = mujoco.MjModel.from_xml_path(str(self.path))
        self.data = mujoco.MjData(self.model)
        self.channels = self.metadata['channels']
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, c['name']) for c in self.channels]
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, c['joint']) for c in self.channels]
        if self.model.nu != 22 or min(self.actuator_ids + self.joint_ids) < 0:
            raise ValueError('Expected 10 arm + 12 independent O6 actuators')
        self.bottle_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'bottle')
        self.bottle_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'bottle_collision')
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def set_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (22,) or not np.isfinite(action).all():
            raise ValueError('Action must contain 22 finite values in metadata channel order')
        for value, channel in zip(action,self.channels,strict=True):
            lo,hi = channel['range']
            if value < lo-1e-9 or value > hi+1e-9:
                raise ValueError(f"Action outside range: {channel['name']}={value}")
        for value, channel, aid in zip(action, self.channels, self.actuator_ids, strict=True):
            if channel['unit'] == 'joint_fraction':
                a, b = channel['joint_range_rad']
                value = a + value * (b - a)
            self.data.ctrl[aid] = value

    def get_action(self):
        values = self.data.ctrl[self.actuator_ids].copy()
        for i, c in enumerate(self.channels):
            if c['unit'] == 'joint_fraction':
                lo, hi = c['joint_range_rad']
                values[i] = (values[i] - lo)/(hi-lo)
        return values

    def set_compensated_action(self, action):
        """Same bounded arm bias feedforward used by the demonstration teacher."""
        self.set_action(action)
        for k, aid in enumerate(self.actuator_ids[:10]):
            dof = self.model.jnt_dofadr[self.joint_ids[k]]
            gain = self.model.actuator_gainprm[aid, 0]
            value = self.data.ctrl[aid]+self.data.qfrc_bias[dof]/gain
            self.data.ctrl[aid] = np.clip(value, *self.model.actuator_ctrlrange[aid])

    def step(self, seconds):
        for _ in range(round(seconds/self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError('Non-finite simulation state')

    def contacts(self):
        hands = np.zeros((2, len(FINGERS)))
        total = 0.0
        records = []
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self.bottle_geom not in [g1, g2]:
                continue
            other = g2 if g1 == self.bottle_geom else g1
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            force = max(0.0, float(wrench[0]))
            total += force
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[other]) or 'world'
            for side_index, prefix in enumerate(['lh_', 'rh_']):
                if name.startswith(prefix):
                    region = next((f for f in FINGERS[1:] if f in name), 'palm')
                    hands[side_index, FINGERS.index(region)] += force
            records.append({'other_body': name, 'other_geom': mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other),
                            'normal_force_N': force, 'position_world_m': contact.pos.tolist(),
                            'position_bottle_m': ((contact.pos-self.data.xpos[self.bottle_body]) @ self.data.xmat[self.bottle_body].reshape(3,3)).tolist()})
        return {'hand_normal_force_N': hands.tolist(), 'bottle_total_normal_force_N': total, 'contacts': records}

    def penetration_report(self, threshold=0.002):
        out = []
        for c in self.data.contact[:self.data.ncon]:
            if c.dist < -threshold:
                names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f'geom_{g}' for g in [c.geom1,c.geom2]]
                out.append({'geoms': names, 'depth_m': float(-c.dist)})
        return out

    def mimic_error(self):
        errors = []
        for spec in self.metadata['mimic_joints']:
            a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, spec['name'])
            b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, spec['joint'])
            errors.append(abs(self.data.qpos[self.model.jnt_qposadr[a]] - float(spec.get('multiplier',1))*self.data.qpos[self.model.jnt_qposadr[b]] - float(spec.get('offset',0))))
        return max(errors, default=0.0)
