"""Five-axis IK: task point position + hand Y axis, with free rotation about that axis.

Kinematic calculations use a separate MjData. They never set the running world's
qpos, object pose, contacts or velocities.
"""
import mujoco
import numpy as np
from scipy.optimize import least_squares


class InfeasiblePose(RuntimeError):
    pass


class ArmIK:
    def __init__(self, scene, side, offset):
        self.model = scene.model
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.indices = np.arange(5) + (0 if side == 'left' else 5)
        self.qa = np.array([self.model.jnt_qposadr[scene.joint_ids[i]] for i in self.indices])
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                     ('lh' if side == 'left' else 'rh')+'_hand_base_link')
        self.offset = np.array(offset, dtype=float)
        self.axis = np.array([0., 0., 1. if side == 'left' else -1.])
        self.lo = np.array([scene.channels[i]['range'][0] for i in self.indices])+.001
        self.hi = np.array([scene.channels[i]['range'][1] for i in self.indices])-.001
        self.side = side

    def solve(self, point, seed=None, axis=None, offset=None, multistart=False):
        point = np.asarray(point, dtype=float)
        axis = self.axis if axis is None else np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        offset = self.offset if offset is None else np.asarray(offset, dtype=float)
        if not np.isfinite(np.r_[point, axis, offset]).all():
            raise InfeasiblePose('Non-finite task pose')

        def residual(q):
            self.data.qpos[self.qa] = q
            mujoco.mj_kinematics(self.model, self.data)
            rotation = self.data.xmat[self.body].reshape(3, 3)
            position = self.data.xpos[self.body]+rotation@offset
            return np.r_[10*(position-point), rotation[:, 1]-axis]

        seeds = [self.data.qpos[self.qa].copy() if seed is None else np.asarray(seed)]
        if seed is None or multistart:
            rng = np.random.default_rng(7)
            seeds.extend(rng.uniform(self.lo, self.hi) for _ in range(12))
        best = None
        for start in seeds:
            result = least_squares(residual, np.clip(start, self.lo, self.hi),
                                   bounds=(self.lo, self.hi), max_nfev=160,
                                   ftol=1e-9, xtol=1e-9, gtol=1e-9)
            if best is None or np.linalg.norm(result.fun) < np.linalg.norm(best.fun):
                best = result
            if np.linalg.norm(result.fun) < 1e-7:
                break
        error = residual(best.x)
        if np.linalg.norm(error[:3])/10 > .002 or np.linalg.norm(error[3:]) > .05:
            raise InfeasiblePose(f'{self.side} unreachable: point={point.tolist()}, '
                                 f'position_error_m={np.linalg.norm(error[:3])/10:.5g}, '
                                 f'axis_error={np.linalg.norm(error[3:]):.5g}')
        return best.x.copy()
