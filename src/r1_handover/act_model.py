"""ACT adaptation: one or two RGB views, 11 actual joints -> Kx11 target commands.

Architecture follows Zhao et al.'s ACT/DETR CVAE; implemented with current
PyTorch. Source references and intentional differences: docs/ACT_TRAINING.md.
ACT reference copyright (c) 2023 Tony Z. Zhao (MIT); DETR reference copyright
(c) Facebook, Inc. and affiliates (Apache-2.0). Notices retained in licenses/.
No environment state, timestamps, right camera or tactile arguments exist here.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops.misc import FrozenBatchNorm2d


def sinusoid(length, dim, device=None):
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    scale = torch.exp(torch.arange(0, dim, 2, device=device)*(-math.log(10000.)/dim))
    result = torch.zeros(length, dim, device=device)
    result[:, 0::2], result[:, 1::2] = (position*scale).sin(), (position*scale).cos()
    return result


def image_position(height, width, dim, device):
    # Normalized 2D DETR sine/cosine positions, computed per camera before concatenation.
    half = dim//2
    scale = 10000 ** (2*torch.div(torch.arange(half, device=device), 2, rounding_mode='floor')/half)
    y, x = torch.meshgrid(torch.arange(1, height+1, device=device),
                          torch.arange(1, width+1, device=device), indexing='ij')
    x = x[..., None]/(width+1e-6)*(2*math.pi)/scale
    y = y[..., None]/(height+1e-6)*(2*math.pi)/scale
    x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), -1).flatten(-2)
    y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), -1).flatten(-2)
    return torch.cat((y, x), -1).reshape(height*width, dim)


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pos, pad=None):
        q = x+pos
        x = self.norm1(x+self.drop(self.attn(q, q, x, key_padding_mask=pad, need_weights=False)[0]))
        return self.norm2(x+self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads, ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, query_pos, memory, memory_pos):
        q = x+query_pos
        x = self.norm1(x+self.drop(self.self_attn(q, q, x, need_weights=False)[0]))
        x = self.norm2(x+self.drop(self.cross_attn(x+query_pos, memory+memory_pos, memory, need_weights=False)[0]))
        return self.norm3(x+self.drop(self.ff(x)))


class ACT(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        self.cameras = list(cfg['cameras'])
        if self.cameras not in (['head', 'left_wrist'], ['head']) or (cfg['state_dim'], cfg['action_dim']) != (11, 11):
            raise ValueError('This release requires the head view alone or head+left_wrist, and 11 left-side channels')
        self.n_cameras = len(self.cameras)
        self.cfg = dict(cfg)
        self.paper_aligned = cfg.get('model_revision', 'legacy_v1') == 'act_paper_v2'
        if cfg.get('model_revision', 'legacy_v1') not in ('legacy_v1', 'act_paper_v2'):
            raise ValueError('Unknown ACT model revision')
        d, k, z = cfg['hidden_dim'], cfg['chunk_size'], cfg['latent_dim']
        if d % 4 or d % cfg['heads']:
            raise ValueError('Hidden dimension must be divisible by 4 and attention heads')
        use_pretrained = cfg['pretrained_backbone'] if pretrained is None else pretrained
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None,
                       norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.image_proj = nn.Conv2d(512, d, 1)
        self.state_proj = nn.Linear(11, d)
        self.z_proj = nn.Linear(z, d)
        self.extra_pos = nn.Embedding(2, d)  # z, qpos; no extra source token for a view ID
        # The author's model reuses each camera's 2D positions without a view ID.
        self.camera_pos = None if self.paper_aligned else nn.Embedding(self.n_cameras, d)
        args = (d, cfg['heads'], cfg['feedforward_dim'], cfg['dropout'])
        if self.paper_aligned:
            encoder, decoder = EncoderLayer(*args), DecoderLayer(*args)
            self.policy_encoder = nn.ModuleList([deepcopy(encoder) for _ in range(cfg['encoder_layers'])])
            self.decoder = nn.ModuleList([deepcopy(decoder) for _ in range(cfg['decoder_layers'])])
            self.decoder_norm = nn.LayerNorm(d)
            # DETR resets policy transformer matrices, not embeddings/backbone.
            for stack in (self.policy_encoder, self.decoder):
                for param in stack.parameters():
                    if param.dim() > 1:
                        nn.init.xavier_uniform_(param)
        else:
            self.policy_encoder = nn.ModuleList([EncoderLayer(*args) for _ in range(cfg['encoder_layers'])])
            self.decoder = nn.ModuleList([DecoderLayer(*args) for _ in range(cfg['decoder_layers'])])
            self.decoder_norm = nn.LayerNorm(d)
        self.queries = nn.Embedding(k, d)
        self.action_head = nn.Linear(d, 11)
        if self.paper_aligned:
            posterior = EncoderLayer(*args)
            self.posterior = nn.ModuleList([deepcopy(posterior) for _ in range(cfg['encoder_layers'])])
        else:
            self.posterior = nn.ModuleList([EncoderLayer(*args) for _ in range(cfg['encoder_layers'])])
        self.cls = nn.Embedding(1, d)
        self.posterior_q = nn.Linear(11, d)
        self.posterior_a = nn.Linear(11, d)
        self.posterior_params = nn.Linear(d, 2*z)
        self.register_buffer('posterior_pos', sinusoid(k+2, d)[None])
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406]).reshape(1, 1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225]).reshape(1, 1, 3, 1, 1))
        self.last_source_shape = None

    def forward(self, qpos, images, actions=None, is_pad=None):
        b = qpos.shape[0]
        if tuple(qpos.shape) != (b, 11) or tuple(images.shape) != (b, self.n_cameras, 3, 480, 640):
            raise ValueError(f'Expected [B,11] state and [B,{self.n_cameras},3,480,640] RGB images')
        if actions is None:
            mu = logvar = None
            z = qpos.new_zeros((b, self.cfg['latent_dim']))
        else:
            if actions.shape != (b, self.cfg['chunk_size'], 11) or is_pad is None:
                raise ValueError('Actions and tail-padding mask required for the CVAE posterior')
            pad = torch.cat((torch.zeros(b, 2, dtype=torch.bool, device=qpos.device), is_pad), 1)
            masked_actions = actions.masked_fill(is_pad[..., None], 0.)
            p = torch.cat((self.cls.weight[None].expand(b, -1, -1),
                           self.posterior_q(qpos)[:, None], self.posterior_a(masked_actions)), 1)
            for layer in self.posterior:
                p = layer(p, self.posterior_pos, pad)
            mu, logvar = self.posterior_params(p[:, 0]).chunk(2, -1)
            z = mu+torch.exp(.5*logvar)*torch.randn_like(mu)
        images = (images-self.rgb_mean)/self.rgb_std
        features = self.image_proj(self.backbone(images.flatten(0, 1)))
        _, d, h, w = features.shape
        if (h, w) != (15, 20):
            raise ValueError('Expected standard stride-32 ResNet output 15x20')
        visual = features.flatten(2).transpose(1, 2).reshape(b, self.n_cameras*h*w, d)
        pos = image_position(h, w, d, images.device)
        if self.camera_pos is None:
            pos = pos.repeat(self.n_cameras, 1)[None]
        else:
            pos = (pos[None]+self.camera_pos.weight[:, None]).reshape(1, self.n_cameras*h*w, d)
        source = torch.cat((self.z_proj(z)[:, None], self.state_proj(qpos)[:, None], visual), 1)
        source_pos = torch.cat((self.extra_pos.weight[None], pos), 1)
        self.last_source_shape = tuple(source.shape)
        for layer in self.policy_encoder:
            source = layer(source, source_pos)
        query_pos = self.queries.weight[None].expand(b, -1, -1)
        decoded = torch.zeros_like(query_pos)
        for layer in self.decoder:
            decoded = layer(decoded, query_pos, source, source_pos)
        return self.action_head(self.decoder_norm(decoded)), mu, logvar


def act_loss(prediction, actions, is_pad, mu, logvar, kl_weight, reduction='valid_elements'):
    valid = (~is_pad).unsqueeze(-1)
    masked = (prediction-actions).abs()*valid
    if reduction == 'all_elements':
        l1 = masked.mean()  # author's policy.py: masked L1, then full tensor mean
    elif reduction == 'valid_elements':
        l1 = masked.sum()/(valid.sum()*actions.shape[-1]).clamp_min(1)
    else:
        raise ValueError('Unknown masked L1 reduction')
    kl = (-.5*(1+logvar-mu.square()-logvar.exp()).sum(-1)).mean()
    return l1+kl_weight*kl, {'l1': l1.detach(), 'kl': kl.detach()}
