"""Two small joint trajectory generators: a scene CVAE and a scene diffusion model.

Both read the 3 s history of every road user in a window, let the road users exchange information through attention and
generate the whole 4.8 s future of the scene in one pass.  They use no map.  They are plain research baselines, not
re-implementations of a published model.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .windows import NF, NH

WIDTH, LATENT, HEADS = 128, 16, 4
N_INPUT = NH * 3 + 2 + 2 + 3 + 2 + 2
SPEED_SCALE = 3.0                   # m/s, unit of the generated change of the mean velocity
KL_WEIGHT = 0.003
DIFFUSION_STEPS = 16
KINDS = ("cvae", "diffusion")


def inputs(windows: dict, origin=(0.0, 0.0)):
    """Model inputs from the history only: features, mask, position and velocity, each padded to (windows, agents, .).

    `origin` is subtracted from the recording coordinates.  A generator must see the coordinates it was trained in.
    """
    p = (np.asarray(windows["hist_pos"], float) - np.asarray(origin)).astype(np.float32)
    ok = np.asarray(windows["hist_valid"], bool)
    if not ok[:, -1].all():
        raise ValueError("every agent must be present at the forecast origin")
    p0, v = p[:, -1], np.zeros((len(p), 2), np.float32)
    for j in (1, 2, 3):             # mean velocity over the last 0.6 s, or over as much of it as was recorded
        v = np.where(ok[:, -1 - j, None], (p0 - p[:, -1 - j]) / (0.2 * j), v)
    h = windows["hist_head"][:, -1]
    past = np.where(ok[..., None], (p - p0[:, None]) / 12.0, 0.0)
    x = np.column_stack([past.reshape(len(p), -1), ok, p0 / 35.0, v / 8.0, np.eye(3)[np.asarray(windows["type"], int)],
                         np.round(windows["shape"][:, :2], 2) / 4.0, np.cos(h), np.sin(h)]).astype(np.float32)
    size = np.diff(windows["offsets"])
    mask = np.arange(size.max())[None] < size[:, None]
    return pad(x, mask), torch.from_numpy(mask), pad(p0, mask), pad(v.astype(np.float32), mask)


def targets(windows: dict, origin=(0.0, 0.0)):
    """Future mean velocities relative to the observed velocity, and the leading samples that were recorded."""
    _, mask, p0, v = inputs(windows, origin)
    m = mask.numpy()
    ok = np.logical_and.accumulate(np.asarray(windows["fut_valid"], bool), axis=1)
    t = (np.arange(1, NF + 1, dtype=np.float32) * 0.2)[None, :, None]
    future = np.asarray(windows["fut_pos"], float) - np.asarray(origin)
    rel = ((future - p0.numpy()[m][:, None]) / t - v.numpy()[m][:, None]) / SPEED_SCALE
    return pad(np.where(ok[..., None], rel, 0.0).astype(np.float32), m), pad(ok.astype(np.float32), m)


def pad(a: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    out = np.zeros(mask.shape + a.shape[1:], np.float32)
    out[mask] = a
    return torch.from_numpy(out)


def mlp(n_in, n_out, width=WIDTH):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, n_out))


class Mix(nn.Module):
    """Attention among the road users of a scene."""

    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.out = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.ffn = mlp(WIDTH, WIDTH, WIDTH * 2)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.n2(x))


class SceneGenerator(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.hist, self.obs, self.interact = mlp(N_INPUT, WIDTH), Mix(), Mix()
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), mlp(WIDTH, 2 * NF))
        if kind == "cvae":
            self.posterior = mlp(WIDTH + 3 * NF, 2 * LATENT)
            self.inp = mlp(WIDTH + LATENT, WIDTH)
        else:
            self.inp = mlp(WIDTH + 2 * NF + 16, WIDTH, WIDTH * 2)
            self.register_buffer("freq", torch.arange(1, 9).float() * math.pi)

    def encode(self, x, mask):
        return self.obs(self.hist(x), mask)

    def decode(self, c, mask, z):
        return self.readout(self.interact(c + self.inp(torch.cat([c, z], -1)), mask)).unflatten(-1, (NF, 2))

    def velocity(self, c, mask, z, t):
        u = t * self.freq[None]
        e = torch.cat([u.sin(), u.cos()], -1)[:, None].expand(-1, c.shape[1], -1)
        return self.decode(c, mask, torch.cat([z.flatten(2), e], -1))

    def loss(self, x, mask, y, ok):
        c = self.encode(x, mask)
        if self.kind == "cvae":
            mu, logvar = self.posterior(torch.cat([c, y.flatten(2), ok], -1)).chunk(2, -1)
            logvar = logvar.clamp(-10, 6)
            error = self.decode(c, mask, mu + (0.5 * logvar).exp() * torch.randn_like(mu)) - y
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1)
            extra = KL_WEIGHT * (kl * ok[:, :, 0]).sum() / ok[:, :, 0].sum().clamp_min(1.0)
        else:
            t = torch.rand((len(x), 1), device=x.device)
            a, noise = t[:, :, None, None] * math.pi / 2, torch.randn_like(y)
            z = torch.where(ok.bool()[..., None], a.cos() * y + a.sin() * noise, noise)
            error, extra = self.velocity(c, mask, z, t) - (a.cos() * noise - a.sin() * y), 0.0
        return (error.square().sum(-1) * ok).sum() / ok.sum().clamp_min(1.0) + extra

    @torch.no_grad()
    def draw(self, x, mask, p0, v, draws: int, rng: torch.Generator):
        """(windows, draws, agents, NF, 2) positions; draw k of a window is one joint sample of its scene."""
        b, n = x.shape[:2]
        c = self.encode(x, mask).repeat_interleave(draws, 0)
        m = mask.repeat_interleave(draws, 0)
        if self.kind == "cvae":
            rel = self.decode(c, m, torch.randn((b * draws, n, LATENT), device=x.device, generator=rng))
        else:
            rel, step = torch.randn((b * draws, n, NF, 2), device=x.device, generator=rng), math.pi / (2 * DIFFUSION_STEPS)
            for j in range(DIFFUSION_STEPS, 0, -1):
                t = torch.full((b * draws, 1), j / DIFFUSION_STEPS, device=x.device)
                rel = rel * math.cos(step) - self.velocity(c, m, rel, t) * math.sin(step)
        time = (torch.arange(1, NF + 1, device=x.device) * 0.2).view(1, 1, 1, NF, 1)
        return p0[:, None, :, None] + time * (v[:, None, :, None] + SPEED_SCALE * rel.reshape(b, draws, n, NF, 2))


def generate(net: SceneGenerator, windows: dict, draws: int = 8, seed: int = 1000, origin=(0.0, 0.0), batch: int = 64,
             device: str = "cpu") -> np.ndarray:
    """(draws, agent rows, NF, 2) in recording coordinates."""
    net = net.to(device).eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    data = [a.to(device) for a in inputs(windows, origin)]
    out = []
    for k in range(0, len(data[0]), batch):
        part = [a[k:k + batch] for a in data]
        out.append(net.draw(*part, draws, rng).transpose(1, 2)[part[1]])              # (agent rows, draws, NF, 2)
    sim = torch.cat(out).permute(1, 0, 2, 3).cpu().numpy().astype(float) + np.asarray(origin)
    if not np.isfinite(sim).all():
        raise FloatingPointError("the generator produced non-finite positions")
    return sim


def train(kind: str, windows: dict, seed: int, origin=(0.0, 0.0), epochs: int = 18, batch: int = 128,
          device: str = "cpu") -> SceneGenerator:
    """Train on recorded windows with fixed settings; the weights of the last epoch are returned."""
    torch.manual_seed(seed)
    net = SceneGenerator(kind).to(device)
    x, mask = (a.to(device) for a in inputs(windows, origin)[:2])
    y, ok = (a.to(device) for a in targets(windows, origin))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=8e-5)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(x), device=device).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[i], mask[i], y[i], ok[i])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        schedule.step()
    return net.eval()


def load(path, device: str = "cpu") -> SceneGenerator:
    s = torch.load(path, map_location=device, weights_only=True)
    net = SceneGenerator(s["kind"])
    net.load_state_dict(s["state"])
    return net.to(device).eval()


def save(net: SceneGenerator, path, seed: int) -> None:
    torch.save(dict(kind=net.kind, seed=seed, state=net.state_dict()), path)
