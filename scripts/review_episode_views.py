"""Export a human-review sheet from actual stored head/left-wrist JPEGs; never edit data."""
import argparse
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--episode', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise FileExistsError('Use a new review sheet path')
a.output.parent.mkdir(parents=True, exist_ok=True)
stages = ['initial_settle', 'five_finger_grip_hold', 'leftward_position_hold', 'final_bottle_stable_hands_clear']
with np.load(a.episode/'trajectory.npz', allow_pickle=False) as trace, h5py.File(a.episode/'episode.hdf5') as f:
    panel = Image.new('RGB', (1280, 480*len(stages)))
    image_times = f['observations/image_time'][:]
    for row, stage in enumerate(stages):
        indices = np.flatnonzero(trace['stage'] == stage)
        if not len(indices):
            raise ValueError(f'Missing stage for review: {stage}')
        time = trace['time'][indices[-1]]
        frame = int(np.searchsorted(image_times, time+1e-9, side='right')-1)
        if frame < 0:
            raise ValueError('No causal image available')
        for column, camera in enumerate(['head', 'left_wrist']):
            value = f[f'observations/images/{camera}'][frame]
            with Image.open(BytesIO(value.tobytes())) as im:
                tile = im.convert('RGB')
            draw = ImageDraw.Draw(tile)
            draw.rectangle((0, 0, 640, 36), fill='#101820')
            draw.text((6, 3), f'{camera} / STORED POLICY RGB / t={image_times[frame]:.2f}s', fill='white')
            draw.text((6, 19), stage+' / review overlay only', fill='white')
            panel.paste(tile, (column*640, row*480))
    panel.save(a.output, quality=90)
print(a.output.resolve())
