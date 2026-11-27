"""Shared bottle-position sampling for demonstrations and independent rollout."""
import numpy as np


def sample_offset(rng, ranges, region='rectangle', radius=None):
    if region == 'rectangle':
        return rng.uniform(-np.asarray(ranges), ranges)
    if region != 'disk' or radius is None or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Disk sampling requires a finite positive radius')
    # sqrt(U) gives uniform area density; uniform radius would crowd the center.
    r = float(radius)*np.sqrt(rng.random())
    theta = rng.uniform(0., 2*np.pi)
    return r*np.array([np.cos(theta), np.sin(theta)])


def in_region(offset, cfg):
    point = np.asarray(offset, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return False
    if cfg.get('sampling_region', 'rectangle') == 'disk':
        return bool(np.linalg.norm(point) <= cfg['position_radius_m']+1e-10)
    return bool(np.all(np.abs(point) <= np.asarray(cfg['position_range_m'])+1e-10))
