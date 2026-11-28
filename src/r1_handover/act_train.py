"""ACT training with reproducible episode epochs; all approved episodes train."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
import yaml

from .act_data import ACTDataset, EpisodeBatchSampler, StepBatchSampler, digest, read_index, statistics, write_json
from .act_model import ACT, act_loss
from .collect import source_hashes
from .scene import ROOT


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def atomic_checkpoint(path, data):
    tmp = path.with_suffix('.partial.pt')
    torch.save(data, tmp)
    tmp.replace(path)


def draw_loss(path):
    rows = [json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines() if s]
    im = Image.new('RGB', (1000, 480), 'white'); draw = ImageDraw.Draw(im)
    draw.text((20, 12), 'TRAINING ONLY: normalized action L1 (blue), KL (orange); no held-out validation', fill='black')
    if rows:
        for field, color, x0, width in [('l1', '#1268b3', 50, 420), ('kl', '#b85b12', 550, 400)]:
            vals = np.array([r[field] for r in rows]); ceiling = max(float(np.max(vals)), 1e-8)
            points = [(x0+width*r['step']/max(rows[-1]['step'], 1), 420-350*v/ceiling) for r, v in zip(rows, vals)]
            draw.rectangle((x0, 60, x0+width, 420), outline='gray')
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            draw.text((x0, 440), f'{field}: last={vals[-1]:.6f}, max={ceiling:.6f}', fill=color)
    im.save(path/'training_curve.png')


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True).float()/255. if k == 'images'
            else v.to(device, non_blocking=True) for k, v in batch.items()}


def prior_diagnostic(model, data, device):
    """Same-training-data diagnostic at z=0; never labelled validation or success."""
    values = []
    model.eval()
    with torch.inference_mode():
        for index in np.linspace(0, len(data)-1, 4, dtype=int):
            sample = data[int(index)]
            batch = move_batch({k: torch.as_tensor(v)[None] for k, v in sample.items()}, device)
            pred, _, _ = model(batch['qpos'], batch['images'])
            valid = (~batch['is_pad'])[..., None]
            values.append(float(((pred-batch['actions']).abs()*valid).sum()/(valid.sum()*11)))
    model.train()
    return float(np.mean(values))


def train(index_path, config_path, output_root, device='cuda', resume=None,
          smoke_steps=None, tiny_model=False, workers=None):
    index_path, config_path = Path(index_path).resolve(), Path(config_path).resolve()
    index = read_index(index_path)
    cfg = yaml.safe_load(config_path.read_text())
    from .pipeline_checks import check_training_profile
    check_training_profile(index, cfg)
    if tiny_model and smoke_steps is None:
        raise ValueError('Tiny architecture is only for explicitly labelled smoke tests')
    if index.get('local_check') and smoke_steps is None:
        raise ValueError('Local fixture cannot be used for formal training')
    if smoke_steps is not None:
        if smoke_steps < 1:
            raise ValueError('Smoke steps must be positive')
        cfg['steps'] = smoke_steps
        cfg['workers'] = 0
    if tiny_model:
        cfg.update(hidden_dim=32, heads=4, encoder_layers=1, decoder_layers=1,
                   feedforward_dim=64, chunk_size=4, batch_size=1, dropout=0., pretrained_backbone=False)
    if cfg.get('steps') is None:
        if cfg.get('sampling') != 'episode_epoch' or cfg.get('epochs', 0) < 1:
            raise ValueError('Epoch-based training requires episode sampling and positive epochs')
        cfg['steps'] = cfg['epochs']*((len(index['episodes'])+cfg['batch_size']-1)//cfg['batch_size'])
    if workers is not None:
        cfg['workers'] = workers
    if cfg['steps'] < 1 or cfg['batch_size'] < 1 or cfg['workers'] < 0:
        raise ValueError('Invalid steps, batch size or workers')
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; inspect driver and shared environment, do not silently train on CPU')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(cfg['seed'])
    out = Path(resume).resolve() if resume else (Path(output_root)/(('smoke_' if smoke_steps else 'train_')+timestamp())).resolve()
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    lock = (out/'.train.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f'Training output: {out}', flush=True)
    if not resume:
        write_json(out/'status.json', {'status': 'preparing', 'training_complete': False})
    fingerprint = {'index_sha256': digest(index_path), 'source_hashes': source_hashes(),
                   'config': cfg, 'smoke_test': smoke_steps is not None, 'tiny_model': tiny_model,
                   'device_type': dev.type}
    if resume:
        if json.loads((out/'fingerprint.json').read_text()) != fingerprint:
            raise ValueError('Data, source, config, smoke mode or device changed; resume refused')
        stats = json.loads((out/'normalization.json').read_text())
    else:
        stats = statistics(index, cfg['std_floor'], cfg.get('statistics_ddof', 0))
        write_json(out/'fingerprint.json', fingerprint)
        write_json(out/'normalization.json', stats)
        write_json(out/'training_index.json', index)
        (out/'training_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        versions = {'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
                    'device': str(dev), 'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                    'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    'worktree_dirty': bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())}
        write_json(out/'environment.json', versions)
    # A restored checkpoint already contains the backbone; never redownload on resume.
    model = ACT(cfg, pretrained=False if resume else None).to(dev)
    params = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer = torch.optim.AdamW([{'params': params, 'lr': cfg['learning_rate']},
                                  {'params': model.backbone.parameters(), 'lr': cfg['backbone_learning_rate']}],
                                 weight_decay=1e-4)
    start = 0
    if resume:
        checkpoint = torch.load(out/'latest.pt', map_location='cpu', weights_only=True)
        if checkpoint['fingerprint'] != fingerprint:
            raise ValueError('Checkpoint provenance mismatch')
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        # torch.load on CPU avoids moving CPU RNG byte tensors to CUDA.
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != 'step':
                    state[key] = value.to(dev)
        torch.set_rng_state(checkpoint['torch_rng'])
        if dev.type == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        start = checkpoint['step']
        # Remove only diagnostic lines newer than the last durable checkpoint.
        log = out/'metrics.jsonl'
        if log.exists():
            retained = [s for s in log.read_text().splitlines() if s and json.loads(s)['step'] <= start]
            log.write_text(''.join(s+'\n' for s in retained))
    data = ACTDataset(index, stats, cfg['chunk_size'])
    if cfg.get('sampling') == 'episode_epoch':
        sampler = EpisodeBatchSampler([len(v[0]) for v in data.values], cfg['batch_size'], start, cfg['steps'], cfg['seed'])
    else:
        sampler = StepBatchSampler(len(data), cfg['batch_size'], start, cfg['steps'], cfg['seed'])
    kwargs = {'num_workers': cfg['workers'], 'pin_memory': dev.type == 'cuda'}
    if cfg['workers']:
        kwargs.update(multiprocessing_context='spawn', prefetch_factor=2)
    # Keep worker base-seed draws separate from model/dropout RNG on resume.
    loader = DataLoader(data, batch_sampler=sampler,
                        generator=torch.Generator().manual_seed(cfg['seed']), **kwargs)
    write_json(out/'status.json', {'status': 'running', 'step': start, 'total_steps': cfg['steps'],
                                  'training_episodes': len(index['episodes']), 'validation_episodes': 0, 'test_episodes': 0})
    model.train()
    timer, last = time.monotonic(), None
    try:
        for step, batch in enumerate(loader, start+1):
            batch = move_batch(batch, dev)
            pred, mu, logvar = model(batch['qpos'], batch['images'], batch['actions'], batch['is_pad'])
            loss, metrics = act_loss(pred, batch['actions'], batch['is_pad'], mu, logvar, cfg['kl_weight'],
                                     cfg.get('loss_reduction', 'valid_elements'))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; stop and preserve run')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            clip = cfg.get('gradient_clip_norm')
            # Infinity measures/checks the gradient without changing finite values.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf') if clip is None else clip,
                                                 error_if_nonfinite=True)
            optimizer.step()
            row = {'step': step, 'loss': float(loss.detach()), 'l1': float(metrics['l1']),
                   'kl': float(metrics['kl']), 'gradient_norm': float(norm),
                   'elapsed_this_session_s': time.monotonic()-timer,
                   'source_shape': list(model.last_source_shape),
                   'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else 0}
            if step == 1 or step % cfg['diagnostic_every'] == 0 or step == cfg['steps']:
                row['training_z0_l1'] = prior_diagnostic(model, data, dev)
            if step == 1 or step % cfg['log_every'] == 0 or 'training_z0_l1' in row:
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                print(json.dumps(row), flush=True)
            if step % cfg['save_every'] == 0 or step == cfg['steps']:
                state = {'format': 'r1_act_checkpoint_v1', 'step': step, 'model': model.state_dict(),
                         'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else [],
                         'fingerprint': fingerprint, 'normalization': stats}
                atomic_checkpoint(out/'latest.pt', state)
                atomic_checkpoint(out/f'step_{step:06d}.pt', state)
                if step == cfg['steps']:
                    atomic_checkpoint(out/'final.pt', state)
                draw_loss(out)
            last = row
    except BaseException as exc:
        write_json(out/'status.json', {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                      'failure': f'{type(exc).__name__}: {exc}', 'latest_completed_step_in_session': last['step'] if last else start,
                                      'resume_from': 'latest.pt if present; otherwise rerun as a new experiment'})
        raise
    write_json(out/'status.json', {'status': 'smoke_complete' if smoke_steps else 'training_complete',
                                  'step': cfg['steps'], 'selected_checkpoint': 'final.pt',
                                  'selection': 'predeclared final update, not selected using rollout results',
                                  'training_episodes': len(index['episodes']), 'validation_episodes': 0, 'test_episodes': 0,
                                  'task_success_not_yet_evaluated': True})
    print(f'Final checkpoint: {out}/final.pt', flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description='Train two-view left-side ACT on all approved episodes')
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/task5_act.yaml')
    p.add_argument('--output', type=Path, default=Path(os.environ.get('R1_OUTPUT_DIR', ROOT/'outputs/phase4-act')))
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke-steps', type=int)
    p.add_argument('--tiny-model', action='store_true')
    p.add_argument('--workers', type=int)
    a = p.parse_args()
    train(a.index, a.config, a.output, a.device, a.resume, a.smoke_steps, a.tiny_model, a.workers)


if __name__ == '__main__':
    main()
