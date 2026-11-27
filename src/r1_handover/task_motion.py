"""Shared carry direction for demonstration planning and independent scoring."""
import math


def lateral_motion(task):
    """Return (left/right, signed world-Y distance, tolerance), in metres.

    Saved historical tasks only have rightward_distance. Keep their meaning
    when replaying/scoring old records; new tasks explicitly select direction.
    """
    motion, validation = task['motion'], task['validation']
    if 'lateral_direction' in motion:
        if 'rightward_distance' in motion:
            raise ValueError('Do not mix lateral and historical rightward configuration')
        direction = motion['lateral_direction']
        distance = float(motion['lateral_distance'])
        tolerance = float(validation['lateral_tolerance_m'])
    else:
        direction = 'right'
        distance = float(motion['rightward_distance'])
        tolerance = float(validation['rightward_tolerance_m'])
    if direction not in ('left', 'right'):
        raise ValueError('lateral_direction must be left or right, in robot coordinates')
    if not (math.isfinite(distance) and math.isfinite(tolerance) and 0 < tolerance < distance):
        raise ValueError('Require finite carry distance > tolerance > 0')
    return direction, distance if direction == 'left' else -distance, tolerance
