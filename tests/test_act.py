"""Meaningful ACT boundaries: causal inputs, loss mask, prior inference, resume sampler."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')

from r1_handover.act_data import ACTDataset, EpisodeBatchSampler, StepBatchSampler, statistics
from r1_handover.act_inference import TemporalEnsembler
from r1_handover.act_model import ACT, act_loss
from r1_handover.act_rollout import select_offset
from r1_handover.scene import ROOT


def tiny_config():
    c = yaml.safe_load((ROOT/'configs/task4_act.yaml').read_text())
    c.update(hidden_dim=32, heads=4, encoder_layers=1, decoder_layers=1,
             feedforward_dim=64, chunk_size=4, dropout=0., pretrained_backbone=False)
    return c


def test_two_view_source_602_prior_and_backward():
    torch.set_num_threads(2); torch.manual_seed(7)
    model = ACT(tiny_config())
    q, images = torch.zeros(1, 11), torch.rand(1, 2, 3, 480, 640)
    a = torch.rand(1, 4, 11); pad = torch.tensor([[False, False, True, True]])
    pred, mu, logvar = model(q, images, a, pad)
    assert model.last_source_shape == (1, 602, 32)
    assert pred.shape == (1, 4, 11) and mu.shape == (1, 32)
    loss, _ = act_loss(pred, a, pad, mu, logvar, 10.)
    loss.backward()
    assert model.backbone[0].weight.grad is not None
    assert torch.isfinite(model.backbone[0].weight.grad).all()
    model.eval()
    with torch.inference_mode():
        first, mu, logvar = model(q, images)
        second, _, _ = model(q, images)
    assert mu is logvar is None and torch.equal(first, second)
    with pytest.raises(ValueError):
        model(q, torch.rand(1, 3, 3, 480, 640))  # right view cannot sneak in


def test_padding_does_not_affect_posterior_or_loss():
    torch.set_num_threads(2); torch.manual_seed(4)
    model = ACT(tiny_config()).eval()
    q, images = torch.zeros(1, 11), torch.rand(1, 2, 3, 480, 640)
    a = torch.zeros(1, 4, 11); pad = torch.tensor([[False, False, True, True]])
    altered = a.clone(); altered[:, 2:] = 9999.
    with torch.inference_mode():
        torch.manual_seed(2); x, mu, lv = model(q, images, a, pad)
        torch.manual_seed(2); y, mu2, lv2 = model(q, images, altered, pad)
        assert torch.equal(x, y) and torch.equal(mu, mu2) and torch.equal(lv, lv2)
        l1, _ = act_loss(x, a, pad, mu, lv, 10.)
        l2, _ = act_loss(x, altered, pad, mu, lv, 10.)
        assert torch.equal(l1, l2)


def test_step_sampler_is_resume_safe():
    all_steps = list(StepBatchSampler(91000, 4, 0, 20, 7))
    resumed = list(StepBatchSampler(91000, 4, 13, 20, 7))
    assert resumed == all_steps[13:]
    assert len({x for b in all_steps for x in b}) > 60


def test_episode_sampler_covers_every_episode_without_length_bias_and_resumes():
    lengths = [2, 20, 200, 2000, 3]
    sampler = EpisodeBatchSampler(lengths, 2, 0, 9, 7)
    batches = list(sampler)
    ends = np.cumsum(lengths)
    for epoch in range(3):
        part = batches[epoch*3:epoch*3+3]
        assert [len(b) for b in part] == [2, 2, 1]
        episodes = [int(np.searchsorted(ends, x, side='right')) for b in part for x in b]
        assert sorted(episodes) == list(range(5))
    assert list(EpisodeBatchSampler(lengths, 2, 4, 9, 7)) == batches[4:]


def test_temporal_ensemble_uses_future_predictions_at_their_absolute_time():
    ensemble = TemporalEnsembler(3, 2, .01)
    first = np.array([[0., 0.], [10., 20.], [30., 40.]])
    np.testing.assert_array_equal(ensemble.update(0, first), [0., 0.])
    # Zero targets are valid. The previous chunk's second action must survive.
    value = ensemble.update(1, np.zeros((3, 2)))
    w = np.exp(-.01)
    np.testing.assert_allclose(value, np.array([10., 20.])/(1+w), rtol=1e-6)
    np.testing.assert_allclose(ensemble.update(2, np.zeros((3, 2))),
                               np.array([30., 40.])/(1+w+w*w), rtol=1e-6)
    np.testing.assert_array_equal(ensemble.update(3, np.zeros((3, 2))), [0., 0.])
    assert ensemble.last_count == len(ensemble.chunks) == 3
    for step in range(4, 20):
        ensemble.update(step, np.zeros((3, 2)))
    assert len(ensemble.chunks) == 3
    with pytest.raises(ValueError): ensemble.update(21, np.zeros((3, 2)))
    with pytest.raises(ValueError): TemporalEnsembler(3, 2, -.01)


def test_author_masked_loss_uses_full_tensor_mean():
    prediction = torch.ones(1, 4, 11)
    target = torch.zeros_like(prediction)
    pad = torch.tensor([[False, False, True, True]])
    mu = logvar = torch.zeros(1, 32)
    loss, metrics = act_loss(prediction, target, pad, mu, logvar, 10., 'all_elements')
    assert loss.item() == metrics['l1'].item() == .5
    assert metrics['kl'].item() == 0


def test_paper_model_has_no_camera_id_and_uses_all_decoder_layers():
    torch.set_num_threads(2)
    cfg = tiny_config(); cfg.update(model_revision='act_paper_v2', decoder_layers=2, encoder_layers=2)
    model = ACT(cfg)
    assert model.camera_pos is None
    # The author's posterior starts with clones of one layer's parameters.
    assert torch.equal(model.posterior[0].ff[0].weight, model.posterior[1].ff[0].weight)
    q, images = torch.zeros(1, 11), torch.rand(1, 2, 3, 480, 640)
    pred, _, _ = model(q, images)
    pred.square().mean().backward()
    for layer in model.decoder:
        assert layer.ff[0].weight.grad is not None
        assert layer.ff[0].weight.grad.abs().sum() > 0
    assert model.last_source_shape == (1, 602, 32)


def test_loader_only_decodes_two_views_and_actual_state(tmp_path):
    from io import BytesIO
    from PIL import Image
    file = tmp_path/'episode.hdf5'
    rgb = np.zeros((480, 640, 3), np.uint8)
    stream = BytesIO(); Image.fromarray(rgb).save(stream, format='JPEG')
    a = np.arange(33, dtype=np.float32).reshape(3, 11)/100
    with h5py.File(file, 'w') as f:
        f.attrs.update(format='r1_vision_episode_v1', complete=True)
        f.create_dataset('action', data=a)
        f.create_dataset('observations/qpos', data=a+1)
        f.create_dataset('observations/image_frame_index', data=[0, 0, 1])
        for name in ['head', 'left_wrist']:
            v = f.create_dataset(f'observations/images/{name}', (2,), dtype=h5py.vlen_dtype(np.dtype('uint8')))
            v[0] = np.frombuffer(stream.getvalue(), np.uint8); v[1] = v[0]
        # Deliberately invalid right image: decoding it would fail.
        f.create_dataset('observations/images/right_wrist', data=[0, 0])
    index = {'cameras': ['head', 'left_wrist'], 'episodes': [{'path': str(file)}]}
    stats = statistics(index)
    data = ACTDataset(index, stats, 4)
    first, between, tail = data[0], data[1], data[2]
    assert first['images'].shape == (2, 3, 480, 640)
    assert np.array_equal(first['images'], between['images'])
    assert tail['is_pad'].tolist() == [False, True, True, True]
    assert np.all(tail['actions'][1:] == 0)
    np.testing.assert_allclose(first['qpos']*stats['qpos_std']+stats['qpos_mean'], a[0]+1)
    np.testing.assert_allclose(first['actions'][0]*stats['action_std']+stats['action_mean'], a[0], atol=1e-7)

    # Exercise actual optimizer/RNG restoration after a durable step checkpoint.
    from r1_handover import act_train
    from r1_handover.act_data import digest
    index.update(format='r1_act_all_train_v1', local_check=True, human_accepted=True,
                 usable_for_training=True, cameras=['head', 'left_wrist'],
                 split_policy='all_train_no_validation_no_test')
    index['episodes'][0].update(episode_id='episode_0000', sha256=digest(file), human_accepted=True)
    ip = tmp_path/'index.json'; ip.write_text(json.dumps(index))
    config = tiny_config(); config.update(save_every=1, log_every=1, diagnostic_every=2, workers=0)
    cp = tmp_path/'config.yaml'; cp.write_text(yaml.safe_dump(config))
    base = act_train.train(ip, cp, tmp_path/'baseline', 'cpu', smoke_steps=2, tiny_model=True)
    atomic = act_train.atomic_checkpoint

    def interrupt_after_durable_step(path, state):
        atomic(path, state)
        if path.name == 'step_000001.pt':
            raise KeyboardInterrupt('simulated interruption after a completed checkpoint')

    # Keep this scoped so global test state is restored even on failure.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(act_train, 'atomic_checkpoint', interrupt_after_durable_step)
        with pytest.raises(KeyboardInterrupt):
            act_train.train(ip, cp, tmp_path/'interrupted', 'cpu', smoke_steps=2, tiny_model=True)
    interrupted = next((tmp_path/'interrupted').iterdir())
    resumed = act_train.train(ip, cp, tmp_path/'unused', 'cpu', resume=interrupted, smoke_steps=2, tiny_model=True)
    first = torch.load(base/'final.pt', map_location='cpu', weights_only=True)
    second = torch.load(resumed/'final.pt', map_location='cpu', weights_only=True)
    assert first['step'] == second['step'] == 2
    assert all(torch.equal(first['model'][k], second['model'][k]) for k in first['model'])
    assert [json.loads(s)['step'] for s in (resumed/'metrics.jsonl').read_text().splitlines()] == [1, 2]


def test_new_position_is_in_range_and_not_training_position():
    index = {'position_range_m': [.003, .005], 'episodes': [{'offset_xy_m': [0., 0.]}]}
    a = select_offset(index, 20261128)
    assert np.all(np.abs(a) <= [.003, .005]) and np.linalg.norm(a) > 1e-6
    assert np.array_equal(a, select_offset(index, 20261128))


def test_index_rejects_unapproved_or_changed_files(tmp_path):
    from r1_handover.act_data import digest, read_index
    blob = tmp_path/'data.hdf5'; blob.write_bytes(b'content bound by sha256')
    index = {'format': 'r1_act_all_train_v1', 'human_accepted': True, 'usable_for_training': True,
             'local_check': True, 'cameras': ['head', 'left_wrist'],
             'split_policy': 'all_train_no_validation_no_test',
             'episodes': [{'episode_id': 'episode_0000', 'path': str(blob),
                           'sha256': digest(blob), 'human_accepted': True}]}
    file = tmp_path/'index.json'; file.write_text(json.dumps(index))
    assert len(read_index(file)['episodes']) == 1
    blob.write_bytes(b'altered')
    with pytest.raises(ValueError):
        read_index(file)
    index['human_accepted'] = False; file.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        read_index(file, verify_hashes=False)


def test_formal_rollout_refuses_changed_source_before_starting_simulation(tmp_path):
    from r1_handover.act_rollout import run
    path = tmp_path/'changed_source.pt'
    torch.save({'format': 'r1_act_checkpoint_v1',
                'fingerprint': {'config': tiny_config(), 'smoke_test': False, 'source_hashes': {}}}, path)
    with pytest.raises(ValueError, match='Source/config changed'):
        run(path, tmp_path/'must-not-create', device='cpu')
    assert not (tmp_path/'must-not-create').exists()
