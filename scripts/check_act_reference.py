"""Offline numerical checks against a SHA-pinned author ACT source checkout.

No download, training or simulation. See docs/ACT_PAPER_AUDIT.md for provenance.
The small upstream class definitions are loaded without its unused IPython and
ALOHA imports. Original source files are never modified.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from r1_handover.act_inference import TemporalEnsembler
from r1_handover.act_model import DecoderLayer, EncoderLayer, act_loss, image_position

COMMIT = '742c753c0d4a5d87076c8f69e5628c79a8cc5488'
FILES = {
    'detr/models/transformer.py': 'c6d2a1e7138e6ca62db7cc61bfc99857fb2a3a9375ba7b304310ca264f357ee2',
    'detr/models/position_encoding.py': '5a8f62c66fc7ec66e862bdfe96e122098b93a688fbed514460990c74fa307151',
}


def reference_classes(root, name, classes):
    file = root/name
    if hashlib.sha256(file.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f'Reference source hash mismatch: {name}')
    tree = ast.parse(file.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if all(m in ('math', 'torch', 'torch.nn.functional', 'copy', 'typing') for m in modules):
                selected.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in classes:
            selected.append(node)
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(file), 'exec'), namespace)
    return namespace


def copy_reference_weights(ours, reference, decoder=False):
    pairs = [('self_attn', 'self_attn' if decoder else 'attn'), ('linear1', 'ff.0'), ('linear2', 'ff.3')]
    if decoder:
        pairs.append(('multihead_attn', 'cross_attn'))
    pairs += [(f'norm{i}', f'norm{i}') for i in range(1, 4 if decoder else 3)]
    source = reference.state_dict()
    state = {}
    for old, new in pairs:
        for key, value in source.items():
            if key.startswith(old+'.'):
                state[new+key[len(old):]] = value
    ours.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2); torch.manual_seed(17)
    ref = reference_classes(args.reference, 'detr/models/transformer.py',
                            {'TransformerEncoderLayer', 'TransformerDecoderLayer', '_get_activation_fn'})
    pos_ref = reference_classes(args.reference, 'detr/models/position_encoding.py', {'PositionEmbeddingSine'})
    batch, length, d, heads, ff = 2, 9, 32, 4, 64
    x, pos = torch.randn(length, batch, d), torch.randn(length, 1, d)
    pad = torch.tensor([[False]*5+[True]*4, [False]*7+[True]*2])
    encoder = ref['TransformerEncoderLayer'](d, heads, ff, dropout=0.).eval()
    ours = EncoderLayer(d, heads, ff, 0.).eval(); copy_reference_weights(ours, encoder)
    with torch.inference_mode():
        expected = encoder(x, src_key_padding_mask=pad, pos=pos).transpose(0, 1)
        actual = ours(x.transpose(0, 1), pos.transpose(0, 1), pad)
    errors = {'encoder_max_abs': float((expected-actual).abs().max())}
    query = torch.randn(6, 1, d)
    a = torch.zeros(6, batch, d); b = a.transpose(0, 1).clone()
    # Compare the paper's final decoder layer, not upstream DETRVAE's hs[0] quirk.
    with torch.inference_mode():
        for _ in range(3):
            decoder = ref['TransformerDecoderLayer'](d, heads, ff, dropout=0.).eval()
            ours = DecoderLayer(d, heads, ff, 0.).eval(); copy_reference_weights(ours, decoder, True)
            a = decoder(a, x, pos=pos, query_pos=query)
            b = ours(b, query.transpose(0, 1), x.transpose(0, 1), pos.transpose(0, 1))
        norm = nn.LayerNorm(d)
        errors['decoder_final_max_abs'] = float((norm(a).transpose(0, 1)-norm(b)).abs().max())
        expected = pos_ref['PositionEmbeddingSine'](d//2, normalize=True)(torch.zeros(1, d, 15, 20))
        actual = image_position(15, 20, d, 'cpu')
        errors['position_max_abs'] = float((expected.flatten(2).transpose(1, 2)[0]-actual).abs().max())
        prediction, actions = torch.randn(2, 5, 11), torch.randn(2, 5, 11)
        mask = torch.tensor([[False]*5, [False]*2+[True]*3])
        mu, lv = torch.randn(2, 32), torch.randn(2, 32)
        target = ((prediction-actions).abs()*~mask[..., None]).mean()+10*(-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean())
        loss, _ = act_loss(prediction, actions, mask, mu, lv, 10., 'all_elements')
        errors['loss_max_abs'] = float((loss-target).abs())
    rng = np.random.default_rng(17)
    matrix = np.zeros((12, 12+4, 3), np.float32)
    ensemble = TemporalEnsembler(4, 3, .01)
    diffs = []
    for t in range(12):
        chunk = rng.normal(size=(4, 3)).astype(np.float32)
        matrix[t, t:t+4] = chunk
        current = matrix[:, t]
        current = current[np.all(current != 0, axis=1)]
        weights = np.exp(-.01*np.arange(len(current))); weights /= weights.sum()
        diffs.append(float(np.max(np.abs(ensemble.update(t, chunk)-(current*weights[:, None]).sum(0)))))
    errors['ensemble_max_abs'] = max(diffs)
    report = {'upstream_commit': COMMIT, 'reference_sha256': FILES, 'errors': errors,
              'tolerance': 1e-5, 'passed': all(e <= 1e-5 for e in errors.values()),
              'scope': 'CPU component equivalence, not trained policy performance or full ALOHA checkpoint compatibility'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
