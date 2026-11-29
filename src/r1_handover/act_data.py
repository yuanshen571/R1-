"""Immutable collection -> explicitly approved all-training index and ACT samples."""
import argparse
from collections import OrderedDict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import yaml

from .dataset import FORMAT, validate_episode

DEFAULT_CAMERAS = ['head', 'left_wrist']
VALID_CAMERA_LISTS = (['head', 'left_wrist', 'right_wrist'], DEFAULT_CAMERAS, ['head'])
APPROVAL = 'User confirmed all 100 demonstrations acceptable and requested all 100 for training; no held-out split.'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def approve_batch(batch, output, local_check=False, authorized_pipeline=False):
    """Caller must have the user's explicit all-episodes approval. Never edits sources."""
    batch, output = Path(batch).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new approval output directory; existing review is preserved')
    manifest = json.loads((batch/'manifest.json').read_text())
    episodes = manifest['episodes']
    if not episodes:
        raise ValueError('Empty collection cannot be approved')
    if authorized_pipeline:
        from .pipeline_checks import check_batch_profile
        check_batch_profile(batch, manifest)
    if len(episodes) != (manifest['config']['count'] if local_check else 100):
        raise ValueError('Exactly 100 successful episodes required outside explicit local checks')
    ids = [e['episode_id'] for e in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate episode IDs')
    with (batch/'review.csv').open(newline='') as f:
        review = list(csv.DictReader(f))
    if {r['episode_id'] for r in review} != set(ids) or len(review) != len(ids):
        raise ValueError('Review rows must match the full batch')
    if any(r['decision'] not in ('pending', 'accept') for r in review):
        raise ValueError('Existing rejection/unknown review decision requires reconciliation')
    cameras = list(manifest['config']['cameras'])
    if cameras not in VALID_CAMERA_LISTS:
        raise ValueError('Unsupported collected camera list')
    rows, common_home, common_schema = [], None, None
    for e in episodes:
        path = (batch/e['path']).resolve()
        if not path.is_relative_to(batch):
            raise ValueError('Episode path escapes the selected batch')
        result = json.loads((path/'result.json').read_text())
        if not all(result.get(k) for k in ['physics_passed', 'data_validated', 'videos_completed']):
            raise ValueError(f'Incomplete episode {e["episode_id"]}')
        checks = result.get('checks', [])
        if len(checks) != 9 or not all(c['passed'] for c in checks):
            raise ValueError('Nine successful physical checks required')
        if (result.get('max_penetration_m', float('inf')) > .002
                or result.get('max_mimic_error_rad', float('inf')) > .03
                or any(result.get('numeric_warnings', [1]))):
            raise ValueError('Physical limits/numeric warning summary invalid')
        if authorized_pipeline:
            from .collect import validate_videos
            validate_videos(path)
        # Recheck the complete JPEG set before binding hashes to the training index.
        report = validate_episode(path/'episode.hdf5', decode_all=True)
        with h5py.File(path/'episode.hdf5', 'r') as f:
            home = f['observations/qpos'][0]
            schema = {k: str(f.attrs[k]) for k in ['channel_names', 'arm_action_limits_rad', 'action_units', 'qpos_units']}
            if common_home is not None and (not np.array_equal(home, common_home) or schema != common_schema):
                raise ValueError('Home and channel mapping must be identical across the batch')
            common_home, common_schema = home.copy(), schema
        rows.append({'episode_id': e['episode_id'], 'path': str(path/'episode.hdf5'),
                     'sha256': digest(path/'episode.hdf5'), 'samples': report['state_action_samples'],
                     'offset_xy_m': e['offset_xy_m'], 'human_accepted': not authorized_pipeline,
                     'user_authorized_training': authorized_pipeline})
        print(f'Approved data audit: {len(rows)}/{len(episodes)}', flush=True)
    output.mkdir(parents=True, exist_ok=False)
    index = {'format': 'r1_act_all_train_v1', 'batch_path': str(batch),
             'batch_manifest_sha256': digest(batch/'manifest.json'), 'human_accepted': not authorized_pipeline,
             'user_authorized_training': authorized_pipeline,
             'approval_basis': ('User authorized a fresh 100-episode leftward collection, technical checks, training and one final rollout; no claim of prior human review of new episodes.'
                                if authorized_pipeline else APPROVAL) if not local_check else 'LOCAL TEST FIXTURE ONLY; not server acceptance',
             'local_check': local_check, 'usable_for_training': True,
             'split_policy': 'all_train_no_validation_no_test', 'cameras': cameras,
             'fixed_initial_left_qpos_rad': common_home.tolist(), 'schema': common_schema,
             'simulation_scene_config': yaml.safe_load((batch/'reference/resolved_scene.yaml').read_text()),
             'simulation_task_config': yaml.safe_load((batch/episodes[0]['path']/'task_config.yaml').read_text()),
             'position_range_m': manifest['config']['position_range_m'],
             'sampling_region': manifest['config'].get('sampling_region', 'rectangle'),
             'position_radius_m': manifest['config'].get('position_radius_m'),
             'episodes': rows}
    if authorized_pipeline:
        from .pipeline_checks import AUTHORIZATIONS
        profile = manifest['config']['task_profile']
        index.update(approval_kind=AUTHORIZATIONS[profile], task_profile=profile, human_review_completed=False)
    write_json(output/'training_index.json', index)
    with (output/'review_accepted.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['episode_id', 'decision', 'notes'])
        for e in rows:
            writer.writerow([e['episode_id'], 'authorized_for_training' if authorized_pipeline else 'accept', index['approval_basis']])
    return index


def read_index(path, verify_hashes=True):
    index = json.loads(Path(path).read_text())
    from .pipeline_checks import AUTHORIZATIONS
    profile = index.get('task_profile')
    authorized = (profile in AUTHORIZATIONS and index.get('user_authorized_training') is True
                  and index.get('approval_kind') == AUTHORIZATIONS[profile])
    if (index.get('format') != 'r1_act_all_train_v1' or not (index.get('human_accepted') or authorized)
            or not index.get('usable_for_training') or index.get('cameras') not in VALID_CAMERA_LISTS
            or index.get('split_policy') != 'all_train_no_validation_no_test'):
        raise ValueError('Explicitly approved all-training index required')
    episodes = index['episodes']
    if not index.get('local_check') and len(episodes) != 100:
        raise ValueError('Formal training requires all 100 episodes')
    if len({e['episode_id'] for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episodes')
    for e in episodes:
        if not (e.get('human_accepted') or authorized and e.get('user_authorized_training') is True) or (verify_hashes and digest(e['path']) != e['sha256']):
            raise ValueError('Unapproved or changed training file')
    return index


def statistics(index, floor=.01, ddof=0):
    values = {'qpos': [], 'action': []}
    for e in index['episodes']:
        with h5py.File(e['path'], 'r') as f:
            values['qpos'].append(f['observations/qpos'][:])
            values['action'].append(f['action'][:])
    result = {'scope': 'all approved training episodes only', 'std_floor': floor, 'ddof': ddof}
    for name, parts in values.items():
        a = np.concatenate(parts).astype(np.float64)
        result[name+'_mean'] = a.mean(0).tolist()
        if len(a) <= ddof:
            raise ValueError('Too few samples for requested normalization standard deviation')
        result[name+'_std'] = np.maximum(a.std(0, ddof=ddof), floor).tolist()
    return result


def decode_jpeg(value):
    with Image.open(BytesIO(value.tobytes())) as im:
        return np.asarray(im.convert('RGB')).copy()


class ACTDataset:
    """Map dataset. No audit NPZ, bottle truth, phase, timestamps or right view exposed."""
    def __init__(self, index, stats, chunk_size):
        self.episodes, self.chunk_size = index['episodes'], chunk_size
        self.cameras = list(index['cameras'])
        if self.cameras not in VALID_CAMERA_LISTS:
            raise ValueError('Unsupported camera list in training index')
        self.stats = {k: np.asarray(v, np.float32) for k, v in stats.items() if k.endswith(('_mean', '_std'))}
        self.values = []
        for e in self.episodes:
            with h5py.File(e['path'], 'r') as f:
                if f.attrs['format'] != FORMAT or not f.attrs['complete']:
                    raise ValueError('Incomplete input')
                self.values.append((f['observations/qpos'][:], f['action'][:],
                                    f['observations/image_frame_index'][:]))
        self.ends = np.cumsum([len(v[0]) for v in self.values])
        self.cache = OrderedDict()

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side='right'))
        t = int(index-(self.ends[episode-1] if episode else 0))
        q, action, frame_index = self.values[episode]
        key = (episode, int(frame_index[t]))
        if key not in self.cache:
            with h5py.File(self.episodes[episode]['path'], 'r') as f:
                self.cache[key] = np.stack([decode_jpeg(f[f'observations/images/{name}'][key[1]])
                                            for name in self.cameras]).transpose(0, 3, 1, 2)
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        valid = min(self.chunk_size, len(action)-t)
        targets = np.zeros((self.chunk_size, 11), np.float32)
        targets[:valid] = (action[t:t+valid]-self.stats['action_mean'])/self.stats['action_std']
        return {'images': self.cache[key].copy(),
                'qpos': (q[t]-self.stats['qpos_mean'])/self.stats['qpos_std'],
                'actions': targets, 'is_pad': np.arange(self.chunk_size) >= valid}


class StepBatchSampler:
    """Step-indexed deterministic sampling also resumes correctly with worker prefetch."""
    def __init__(self, length, batch_size, start, stop, seed):
        self.length, self.batch_size, self.start, self.stop, self.seed = length, batch_size, start, stop, seed

    def __iter__(self):
        for step in range(self.start, self.stop):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            yield rng.integers(self.length, size=self.batch_size).tolist()

    def __len__(self):
        return self.stop-self.start


class EpisodeBatchSampler:
    """One random start per episode per shuffled epoch, as in the author's loader.

    Flat indices reuse ACTDataset's causal sparse-image reader. The final partial
    batch is retained. Epoch-indexed randomness preserves exact resume/prefetch.
    """
    def __init__(self, lengths, batch_size, start, stop, seed):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        if self.lengths.ndim != 1 or not len(self.lengths) or np.any(self.lengths < 1) or batch_size < 1:
            raise ValueError('Positive episode lengths and batch size required')
        self.offsets = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.batch_size, self.start, self.stop, self.seed = batch_size, start, stop, seed
        self.batches_per_epoch = (len(self.lengths)+batch_size-1)//batch_size

    def __iter__(self):
        previous_epoch, starts, order = None, None, None
        for step in range(self.start, self.stop):
            epoch, batch = divmod(step, self.batches_per_epoch)
            if epoch != previous_epoch:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
                order = rng.permutation(len(self.lengths))
                starts = rng.integers(self.lengths)
                previous_epoch = epoch
            episodes = order[batch*self.batch_size:(batch+1)*self.batch_size]
            yield (self.offsets[episodes]+starts[episodes]).tolist()

    def __len__(self):
        return self.stop-self.start


def main():
    p = argparse.ArgumentParser(description='Record the user-approved 100 episodes as all-training data')
    p.add_argument('--batch', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    basis = p.add_mutually_exclusive_group(required=True)
    basis.add_argument('--user-approved-all', action='store_true',
                   help='Authorized: user confirmed all episodes acceptable in this chat')
    basis.add_argument('--authorized-new-leftward-pipeline', action='store_true',
                       help='User authorized new leftward collection and training after technical checks; no retrospective human-review claim')
    p.add_argument('--local-check', action='store_true', help='Small local fixtures only, clearly marked')
    a = p.parse_args()
    approve_batch(a.batch, a.output, a.local_check, a.authorized_new_leftward_pipeline)
    print(f'Training index: {a.output.resolve()}/training_index.json', flush=True)


if __name__ == '__main__':
    main()
