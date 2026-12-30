"""Pure tensor adapters for batch-one text. State goes in and out explicitly."""

import torch
from torch.nn import functional as F


def rms(x, weight, eps):
    value = x.float()
    scale = torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (value * scale * (1 + weight.float())).to(x.dtype)


def rotate(x, cos, sin):
    rotary, tail = x.split((cos.size(-1), x.size(-1) - cos.size(-1)), -1)
    real, imag = rotary.chunk(2, -1)
    return torch.cat((rotary * cos + torch.cat((-imag, real), -1) * sin, tail), -1)


def positions(c, pos):
    # The temporal, height and width coordinates coincide for plain text.
    exponent = torch.arange(0, c.rotary_dim, 2, device=pos.device).float() / c.rotary_dim
    phase = torch.outer(pos.float(), 1 / (c.rope_parameters["rope_theta"] ** exponent)).repeat(1, 2)
    return phase.cos().bfloat16(), phase.sin().bfloat16()


def attention_context(q, k, v):
    rows, dim = q.size(2), q.size(3)
    groups = q.size(1) // k.size(1)
    scores = (q @ k.repeat_interleave(groups, dim=1).transpose(-1, -2)) * (dim**-0.5)
    if rows > 1:
        future = torch.ones((rows, k.size(2)), dtype=torch.bool, device=q.device).triu(k.size(2) - rows + 1)
        scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
    probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return probs @ v.repeat_interleave(groups, dim=1)


def attention(
    c, x, past_k, past_v, cos, sin, wq, wk, wv, q_scale, k_scale, wo, *, slot=None, core=attention_context
):
    rows, dim = x.size(1), c.head_dim
    q, gate = F.linear(x, wq).view(1, rows, c.num_attention_heads, 2 * dim).chunk(2, -1)
    k = F.linear(x, wk).view(1, rows, c.num_key_value_heads, dim)
    v = F.linear(x, wv).view_as(k).transpose(1, 2)
    q = rotate(rms(q, q_scale, c.rms_norm_eps).transpose(1, 2), cos, sin)
    k = rotate(rms(k, k_scale, c.rms_norm_eps).transpose(1, 2), cos, sin)
    if slot is None:
        k, v = torch.cat((past_k, k), 2), torch.cat((past_v, v), 2)
    else:
        # Only the private single-row decode plan borrows mutable storage.
        # This is the causal row, independent of the supplied rotary phase.
        k = past_k.index_copy_(2, slot, k)
        v = past_v.index_copy_(2, slot, v)
    context = core(q, k, v).transpose(1, 2)
    return F.linear((context * gate.sigmoid()).flatten(2), wo), k, v


def correction(decayed, k, v, beta):
    return (v - (decayed * k.unsqueeze(-1)).sum(-2)) * beta.unsqueeze(-1)


def correct(q, k, v, beta, decayed):
    change = correction(decayed, k, v, beta)
    updated = decayed + k.unsqueeze(-1) * change.unsqueeze(-2)
    return (updated * q.unsqueeze(-1)).sum(-2), updated


def recurrent(q, k, v, beta, log_decay, state):
    """The one-token update also serves as a sequential cross-check for prefill."""
    outputs = []
    for t in range(q.size(1)):
        decayed = state * log_decay[:, t, :, None, None].exp()
        value, state = correct(q[:, t], k[:, t], v[:, t], beta[:, t], decayed)
        outputs.append(value)
    return torch.stack(outputs, dim=1), state


def chunked(q, k, v, beta, log_decay, state):
    """Batch the same delta updates in groups of 64 with FP32 triangular substitution."""
    width, rows = 64, q.size(1)

    def blocks(x):
        padded = F.pad(x.transpose(1, 2).contiguous(), (0, 0, 0, (-rows) % width))
        return padded.unflatten(2, (-1, width))

    query, key, value = map(blocks, (q, k, v))
    rate = blocks(log_decay.unsqueeze(-1)).squeeze(-1).cumsum(-1)
    step = blocks(beta.unsqueeze(-1))
    decay = (rate[..., :, None] - rate[..., None, :]).tril().exp().tril()
    weighted = step * key
    # Solve (I + L) M = I, with L strictly lower triangular. Preserving the
    # reduction order matters at the following BF16 rounding boundary.
    inverse = -((weighted @ key.transpose(-1, -2)) * decay).tril(-1)
    for t in range(1, width):
        row = inverse[..., t, :t]
        row.add_((row.unsqueeze(-1) * inverse[..., :t, :t]).sum(-2))
    inverse.diagonal(dim1=-2, dim2=-1).fill_(1)
    updates = inverse @ (step * value)
    history = inverse @ (weighted * rate.exp().unsqueeze(-1))
    results = []
    for i in range(query.size(2)):
        qi, ki, r = query[:, :, i], key[:, :, i], rate[:, :, i]
        delta = updates[:, :, i] - history[:, :, i] @ state
        scores = (qi @ ki.transpose(-1, -2)) * decay[:, :, i]
        results.append((qi * r.exp().unsqueeze(-1)) @ state + scores @ delta)
        remaining = (r[..., -1:] - r).exp().unsqueeze(-1)
        state = state * r[..., -1, None, None].exp() + (ki * remaining).transpose(-1, -2) @ delta
    return torch.cat(results, 2)[:, :, :rows].transpose(1, 2), state


def project_delta(c, x, history, wqkv, kernel, wa, wb, log_rate, bias):
    rows = x.size(1)
    raw = torch.cat((history, F.linear(x, wqkv).transpose(1, 2)), -1)
    history = raw[..., -c.linear_conv_kernel_dim :].clone()
    convolved = F.conv1d(raw, kernel, groups=c.conv_width)[..., -rows:]
    q, k, v = F.silu(convolved).transpose(1, 2).split((c.key_width, c.key_width, c.value_width), -1)

    def unit(t):
        t = t.view(1, rows, c.linear_num_key_heads, c.linear_key_head_dim)
        return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).float()

    q = unit(q) * (c.linear_key_head_dim**-0.5)
    k = unit(k)
    v = v.view(1, rows, c.linear_num_value_heads, c.linear_value_head_dim).float()
    beta = F.linear(x, wb).sigmoid().float()
    log_decay = -log_rate.float().exp() * F.softplus(F.linear(x, wa).float() + bias)
    return q, k, v, beta, log_decay, history


def output_delta(c, x, value, wz, scale, wo):
    value = value.to(x.dtype).float()
    normed = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + c.rms_norm_eps)
    z = F.linear(x, wz).view_as(value)
    mixed = (normed.to(x.dtype) * scale * F.silu(z.float())).to(x.dtype)
    return F.linear(mixed.flatten(2), wo)


def delta(
    c, x, history, state, wqkv, kernel, wz, wa, wb, log_rate, bias, scale, wo,
    *, prefill=chunked, has_history=True,
):
    q, k, v, beta, log_decay, history = project_delta(c, x, history, wqkv, kernel, wa, wb, log_rate, bias)
    # HF uses the chunk rule for a cold one-row prefill. The two accumulation
    # orders can round differently even when all incoming state is zero.
    update = recurrent if has_history and x.size(1) == 1 else prefill
    value, state = update(q, k, v, beta, log_decay, state)
    return output_delta(c, x, value, wz, scale, wo), history, state


def decode_project(c, *args):
    q, k, v, beta, log_decay, history = project_delta(c, *args)
    return q[:, 0], k[:, 0], v[:, 0], beta[:, 0], log_decay.exp().reshape(-1), history


def decode_finish(c, x, q, k, v, beta, decayed, wz, scale, wo):
    value, state = correct(q, k, v, beta, decayed)
    return output_delta(c, x, value[:, None], wz, scale, wo), state


def mlp(x, gate_w, up_w, down_w):
    # HF rounds SiLU to BF16 before multiplication, unlike the Qwen2 demo.
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)
