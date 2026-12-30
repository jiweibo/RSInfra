"""Torch CPU leaf implementations for BLIP. All scheduling and parameter wiring live in MLIR."""

import math
from functools import partial
from itertools import pairwise

import torch
import torch.nn.functional as F


def patch(pixels, cls, positions, kernel, bias):
    grid = F.conv2d(pixels, kernel, bias, stride=kernel.size(-1))
    return (torch.cat((cls, grid.flatten(2).transpose(1, 2)), 1) + positions)[0]


def norm(x, scale, bias, *, eps=1e-12):
    return F.layer_norm(x, (x.size(-1),), scale, bias, eps)


vision_norm = partial(norm, eps=1e-5)


def vision_attention(c, x, scale, bias, qkv, offset, projection, out_bias):
    a = F.linear(vision_norm(x, scale, bias)[None], qkv, offset)
    q, k, v = a.view(1, len(x), 3, c.num_key_value_heads, c.head_dim).permute(2, 0, 3, 1, 4)
    prob = ((q @ k.transpose(-1, -2)) * (c.head_dim**-0.5)).softmax(-1)
    mixed = (prob @ v).transpose(1, 2).reshape(1, len(x), c.hidden_size)
    return F.linear(mixed, projection, out_bias)[0] + x


def feed_forward(x, up, up_bias, down, down_bias):
    return F.linear(F.gelu(F.linear(x, up, up_bias)), down, down_bias)


def vision_mlp(x, scale, bias, *params):
    return feed_forward(vision_norm(x, scale, bias)[None], *params)[0] + x


def project_kv(x, key, kb, value, vb):
    return F.linear(x[None], key, kb)[0], F.linear(x[None], value, vb)[0]


def segmented(fn, x, segments, *params):
    # Each linear and reduction has the same extent as the independent unpadded request.
    return torch.cat([fn(x[l:r][None], *params)[0] for l, r in pairwise(segments.tolist())])


def attend(c, x, k, v, query, qb, dense, db, scale, bias, *, causal):
    def heads(value):
        return value.view(1, -1, c.num_key_value_heads, c.head_dim).transpose(1, 2)

    q = heads(F.linear(x[None], query, qb))
    scores = (q @ heads(k).transpose(-1, -2)) / math.sqrt(c.head_dim)
    if causal:
        future = torch.ones((len(x), len(k)), dtype=torch.bool).triu(1 + len(k) - len(x))
        scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
    mixed = (scores.softmax(-1) @ heads(v)).transpose(1, 2).reshape(1, len(x), c.hidden_size)
    return norm(F.linear(mixed, dense, db) + x[None], scale, bias)[0]


def self_attention(c, x, segments, past, old_k, old_v, query, qb, *params):
    outputs, keys, values = [], [], []
    for (l, r), (a, b) in zip(pairwise(segments.tolist()), pairwise(past.tolist()), strict=True):
        k, v = project_kv(x[l:r], *params[:4])
        keys.append(k.reshape(-1, c.num_key_value_heads, c.head_dim))
        values.append(v.reshape_as(keys[-1]))
        k, v = torch.cat((old_k[a:b], keys[-1])), torch.cat((old_v[a:b], values[-1]))
        outputs.append(attend(c, x[l:r], k, v, query, qb, *params[4:], causal=True))
    return torch.cat(outputs), torch.cat(keys), torch.cat(values)


def cross_attention(c, x, segments, k, v, *params):
    outputs = []
    for i, (l, r) in enumerate(pairwise(segments.tolist())):
        block = slice(i * c.rows, (i + 1) * c.rows)
        outputs.append(attend(c, x[l:r], k[block], v[block], *params, causal=False))
    return torch.cat(outputs)


def mlp(x, up, ub, down, db, scale, bias):
    return norm(feed_forward(x, up, ub, down, db) + x, scale, bias)


def head(x, dense, db, scale, bias, out_bias, tied):
    transformed = norm(F.gelu(F.linear(x, dense, db)), scale, bias)
    return F.linear(transformed, tied, out_bias)


def adapters(c):
    return {
        "torch.patch": patch,
        "torch.vision_attention": partial(vision_attention, c),
        "torch.vision_mlp": vision_mlp,
        "torch.vision_norm": vision_norm,
        "torch.project_kv": project_kv,
        "torch.unpack_kv": lambda x: x.split(c.hidden_size, dim=1),
        "torch.embed": F.embedding,
        "torch.position": F.embedding,
        "torch.norm": partial(segmented, norm),
        "torch.self_attention": partial(self_attention, c),
        "torch.cross_attention": partial(cross_attention, c),
        "torch.mlp": partial(segmented, mlp),
        "torch.head": partial(segmented, head),
        "torch.select": lambda logits, rows: logits.index_select(0, rows),
    }
