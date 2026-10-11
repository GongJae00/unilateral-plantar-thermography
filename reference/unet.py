"""Learned references: U-Nets that predict the temperature distribution at a hole's centre.

The output per pixel is a mean and a log variance, and for the Student-t likelihood a degrees-of-freedom value; the
prediction is read at the hole's centre pixel.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import special

from reference.holes import RADII_CM, holes


class UNet(nn.Module):
    """Outputs per pixel: mean, log variance, and for the Student-t likelihood a raw degrees-of-freedom value.
    linear=True drops normalisation and activations and pools by averaging, so every output is a linear
    function of the inputs: the same architecture with its nonlinearity removed (reference l)."""

    def __init__(self, in_ch=5, width=32, out_ch=2, linear=False):
        super().__init__()
        def block(i, o):
            if linear:
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1))
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        w = [width, width * 2, width * 4, width * 8]
        self.pool = F.avg_pool2d if linear else F.max_pool2d
        self.down = nn.ModuleList([block(in_ch, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else self.pool(x, 2))
            skips.append(x)
        for b, s in zip(self.up, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, size=s.shape[-2:], mode='nearest'), s], 1))
        return self.head(x).unbind(1)


# The learned references: c sees the same foot only, d both feet. Two variants of d move where it reads its context:
# l is the same network without its nonlinearity, r is trained with warm and cold blobs added to its context.
NETS = {'c': dict(both_feet=False, linear=False, corrupt=False), 'd': dict(both_feet=True, linear=False, corrupt=False),
        'l': dict(both_feet=True, linear=True, corrupt=False), 'r': dict(both_feet=True, linear=False, corrupt=True)}


def degrees_of_freedom(raw):
    """Student-t degrees of freedom kept above 2 so that the variance exists."""
    return 2 + F.softplus(raw)


def predictive_z(target, loc, var, df):
    """Normal quantile of the seed-mixture PIT of target. loc, var, df are (n, seeds); for Student-t heads the stored
    variance is the squared scale."""
    # stdtr is the Student-t CDF and ndtri the normal quantile, evaluated in float64 as scipy.stats does.
    standardised = ((target[:, None] - loc) / np.sqrt(var)).astype(np.float64)
    pit = special.stdtr(np.where(np.isinf(df), 1e6, df), standardised).mean(1)
    return special.ndtri(np.clip(pit, 1e-9, 1 - 1e-9))


def nll(out, target, likelihood):
    """Per-pixel negative log-likelihood of the target deviation.
    beta_nll weights the Gaussian NLL by the detached variance to the power 0.5 (Seitzer et al. 2022),
    so low-variance pixels do not dominate the mean fit."""
    mean, log_var = out[0], out[1]
    if likelihood == 'student_t':
        scale = (0.5 * log_var).exp()
        return -torch.distributions.StudentT(degrees_of_freedom(out[2]), mean, scale).log_prob(target)
    gaussian = 0.5 * (log_var + (target - mean) ** 2 / log_var.exp())
    if likelihood == 'beta_nll':
        return gaussian * log_var.exp().detach() ** 0.5
    return gaussian


def unet_inputs(temp, mask, ref_temp, ref_mask, hole, both_feet):
    """Channels: context deviation, context mask, foot mask, reference deviation, reference mask.
    Deviations are relative to the context mean, so the network predicts shape, not level.
    The same-foot network (c) gets zeros in the reference channels."""
    ctx = mask & ~hole
    mu = (temp * ctx).sum((-2, -1), keepdim=True) / ctx.sum((-2, -1), keepdim=True)
    ref = (ref_temp - mu) * ref_mask if both_feet else torch.zeros_like(temp)
    ref_m = ref_mask.float() if both_feet else torch.zeros_like(temp)
    return torch.stack([(temp - mu) * ctx, ctx.float(), mask.float(), ref, ref_m], 1), mu


def random_holes(mask, ref_mask, scale, rng):
    """Training holes centred on pixels covered by both feet, with radius uniform from 0.8 times the smallest to 1.2 times
    the largest evaluation radius (records/full_foot_zmap.json)."""
    low, high = 0.8 * min(RADII_CM), 1.2 * max(RADII_CM)
    centres, radius = [], []
    for m, r in zip(mask, ref_mask):
        both = np.flatnonzero(m & r)
        centres.append(divmod(both[rng.integers(len(both))], m.shape[1]))
        radius.append(rng.uniform(low, high))
    return holes(mask, centres, radius, scale[:, 0], scale[:, 1])


def random_blobs(mask, hole, scale, rng):
    """Context corruption for leak-robust training: one isotropic Gaussian blob per foot with probability 1/2,
    FWHM 0.8-4 cm, amplitude +-0.3-4 degC, centred near the hole (half the time) or anywhere on the foot. The
    shape family is deliberately not the bioheat generator used for evaluation."""
    out = np.zeros(mask.shape, dtype=np.float32)
    rr, cc = np.ogrid[:mask.shape[1], :mask.shape[2]]
    for i, (m, h) in enumerate(zip(mask, hole)):
        if rng.uniform() < 0.5:
            continue
        rows, cols = np.where(h if rng.uniform() < 0.5 and h.any() else m)
        k = rng.integers(len(rows))
        sigma = rng.uniform(0.8, 4.0) / 2.3548
        amplitude = rng.choice([-1, 1]) * rng.uniform(0.3, 4.0)
        d2 = ((rr - rows[k]) * scale[i][0]) ** 2 + ((cc - cols[k]) * scale[i][1]) ** 2
        out[i] = amplitude * np.exp(-0.5 * d2 / sigma ** 2) * m
    return out


def train_unet(data, scale, train_idx, both_feet, seed, device, epochs, likelihood, batch=32, width=32, linear=False, corrupt=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = UNet(width=width, out_ch=3 if likelihood == 'student_t' else 2, linear=linear).to(device)
    # A deep linear network has no normalisation to keep products of weights in range: lower rate, clipped steps.
    max_lr = 3e-4 if linear else 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=max_lr, weight_decay=1e-4)
    n_batches = int(np.ceil(len(train_idx) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=epochs * n_batches)
    t = {k: torch.as_tensor(data[k][train_idx], device=device) for k in ['temp', 'mask', 'ref_temp', 'ref_mask']}
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(train_idx)), n_batches):
            idx = train_idx[b]
            hole = torch.as_tensor(random_holes(data['mask'][idx], data['ref_mask'][idx], scale[idx], rng), device=device)
            seen = t['temp'][b]
            if corrupt:
                seen = seen + torch.as_tensor(random_blobs(data['mask'][idx], hole.cpu().numpy(), scale[idx], rng), device=device)
            x, mu = unet_inputs(seen, t['mask'][b], t['ref_temp'][b], t['ref_mask'][b], hole, both_feet)
            out = net(x)
            sel = hole & t['mask'][b]
            loss = nll([o[sel] for o in out], (t['temp'][b] - mu)[sel], likelihood).mean()
            opt.zero_grad()
            loss.backward()
            if linear:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
    return net.eval()


def load_nets(nets_dir, fold, seeds, likelihood, device, names=('c', 'd')):
    """The cross-fitted U-Nets of one fold: {name: [one per seed]}."""
    out_ch = 3 if likelihood == 'student_t' else 2
    nets = {}
    for v in names:
        nets[v] = []
        for seed in seeds:
            net = UNet(out_ch=out_ch, linear=NETS[v]['linear']).to(device)
            net.load_state_dict(torch.load(Path(nets_dir) / f'{v}_fold{fold}_seed{seed}.pt', map_location=device))
            nets[v].append(net.eval())
    return nets


@torch.inference_mode()
def unet_at(net, temp, mask, ref_temp, ref_mask, hole_stack, centres, both_feet, device, batch=256):
    """Predicted mean, variance (Gaussian) or squared scale (Student-t), and degrees of freedom
    (infinite for Gaussian heads) at each hole's centre pixel for one foot. temp and ref_temp are (H, W),
    or one image per hole (n, H, W) when a hotspot amplitude changes between holes."""
    means, variances, dfs = [], [], []
    temps, refs = np.broadcast_to(temp, hole_stack.shape), np.broadcast_to(ref_temp, hole_stack.shape)
    base = [torch.as_tensor(a[None], device=device) for a in (mask, ref_mask)]
    for s in range(0, len(hole_stack), batch):
        h = torch.as_tensor(hole_stack[s:s + batch], device=device)
        n = len(h)
        t = torch.as_tensor(np.ascontiguousarray(temps[s:s + n]), device=device)
        r = torch.as_tensor(np.ascontiguousarray(refs[s:s + n]), device=device)
        x, mu = unet_inputs(t, base[0].expand(n, -1, -1), r, base[1].expand(n, -1, -1), h, both_feet)
        out = net(x)
        c = torch.as_tensor(centres[s:s + n], device=device)
        k = torch.arange(n, device=device)
        at = [o[k, c[:, 0], c[:, 1]] for o in out]
        means.append((at[0] + mu[:, 0, 0]).cpu().numpy())
        variances.append(at[1].exp().cpu().numpy())
        dfs.append(degrees_of_freedom(at[2]).cpu().numpy() if len(at) == 3 else np.full(n, np.inf))
    return np.concatenate(means), np.concatenate(variances), np.concatenate(dfs)
