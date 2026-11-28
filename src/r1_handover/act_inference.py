"""ACT Algorithm 2: combine predictions for the same absolute control step."""
from collections import deque

import numpy as np


class TemporalEnsembler:
    """Oldest-to-newest exponential weights, matching the author's ACT code.

    Occupancy is explicit: zero is a valid target, especially for open fingers.
    The upstream ``all(action != 0)`` occupancy test would discard those targets.
    Only the last K chunks are retained; model inputs never include this buffer.
    """
    def __init__(self, chunk_size, action_dim, coefficient=.01):
        if chunk_size < 1 or action_dim < 1 or not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError('Invalid temporal ensemble dimensions or coefficient')
        self.chunk_size, self.action_dim = chunk_size, action_dim
        self.coefficient = coefficient
        self.chunks = deque()
        self.next_step, self.last_count = 0, 0

    def update(self, step, prediction):
        if step != self.next_step:
            raise ValueError('Temporal ensemble requires one query per consecutive control step, starting at zero')
        prediction = np.asarray(prediction, dtype=np.float32)
        if prediction.shape != (self.chunk_size, self.action_dim) or not np.isfinite(prediction).all():
            raise ValueError('Invalid predicted action chunk')
        while self.chunks and self.chunks[0][0]+self.chunk_size <= step:
            self.chunks.popleft()
        self.chunks.append((step, prediction.copy()))
        current = np.stack([chunk[step-origin] for origin, chunk in self.chunks])
        weights = np.exp(-self.coefficient*np.arange(len(current)))
        weights /= weights.sum()
        self.last_count = len(current)
        self.next_step += 1
        return np.sum(current*weights[:, None], axis=0).astype(np.float32)
