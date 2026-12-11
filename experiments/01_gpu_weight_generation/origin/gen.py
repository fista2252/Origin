"""Generators: conditional regression (deterministic) and conditional DDPM (stochastic).
Both are plain residual MLPs over the full 1,633-dim standardized, aligned weight vector.
"""
import math
import torch
import torch.nn as nn
from .core import FAMILIES, NPARAM

def cond_vec(fam, p, device):
    """Descriptor only: family one-hot + scalar p + Fourier features of p. No task samples."""
    fam = torch.as_tensor(fam, device=device)
    p = torch.as_tensor(p, device=device, dtype=torch.float32)[:, None]
    k = torch.arange(1, 5, device=device) * math.pi
    return torch.cat([nn.functional.one_hot(fam, len(FAMILIES)).float(), p,
                      torch.sin(k * p), torch.cos(k * p)], 1)
COND_DIM = len(FAMILIES) + 1 + 8

class ResMLP(nn.Module):
    def __init__(self, d_in, d_out, width=512, blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                                  nn.Linear(width, width)) for _ in range(blocks))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d_out))
    def forward(self, h):
        h = self.inp(h)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)

T = 200
def _abar(device):
    s = torch.arange(T + 1, device=device) / T
    f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
    return (f[1:] / f[0]).clamp(1e-5, 1)

def temb(t, device):
    k = torch.exp(torch.linspace(0, math.log(1000), 8, device=device))
    a = t[:, None].float() / T * k
    return torch.cat([a.sin(), a.cos()], 1)

class Generator:
    def __init__(self, kind, device, seed, nparam=NPARAM, cond_dim=COND_DIM):
        torch.manual_seed(seed)
        self.kind, self.device, self.nparam = kind, device, nparam
        d_in = cond_dim + (nparam + 16 if kind != "reg" else 0)
        self.net = ResMLP(d_in, nparam).to(device)
        self.abar = _abar(device)
        self.clip = 6.0  # fixed a priori, not tuned

    def nparams(self):
        return sum(p.numel() for p in self.net.parameters())

    def loss(self, z, c):
        if self.kind == "reg":
            return ((self.net(c) - z) ** 2).mean(1)
        t = torch.randint(0, T, (z.shape[0],), device=self.device)
        ab = self.abar[t][:, None]
        eps = torch.randn_like(z)
        zt = ab.sqrt() * z + (1 - ab).sqrt() * eps
        target = z if self.kind == "diffx0" else eps   # diffx0: predict clean weights directly
        return ((self.net(torch.cat([zt, temb(t, self.device), c], 1)) - target) ** 2).mean(1)

    @torch.inference_mode()
    def sample(self, c, gen=None):
        self.net.eval()
        if self.kind == "reg":
            return self.net(c)
        z = torch.randn(c.shape[0], self.nparam, device=self.device, generator=gen)
        for t in reversed(range(T)):
            tt = torch.full((c.shape[0],), t, device=self.device)
            ab = self.abar[t]
            ab_prev = self.abar[t - 1] if t > 0 else torch.tensor(1.0, device=self.device)
            beta = (1 - ab / ab_prev).clamp(max=0.999)
            out = self.net(torch.cat([z, temb(tt, self.device), c], 1))
            # x0-parameterised posterior with clamping (standardized units) for stability
            x0 = out if self.kind == "diffx0" else (z - (1 - ab).sqrt() * out) / ab.sqrt()
            x0 = x0.clamp(-self.clip, self.clip)
            mean = (ab_prev.sqrt() * beta * x0 + (1 - beta).sqrt() * (1 - ab_prev) * z) / (1 - ab)
            if t > 0:
                var = beta * (1 - ab_prev) / (1 - ab)
                z = mean + var.sqrt() * torch.randn(z.shape, device=self.device, generator=gen)
            else:
                z = mean
        return z

def train_generator(kind, tz, tc, az, ac, aux_w, steps, seed, device, bs=32, lr=3e-4):
    """Matched schedule: every step = bs target slots + bs auxiliary slots.
    aux_w=0 masks the auxiliary slots (arm A1); az/ac decide what fills them (A2/B/C/D)."""
    G = Generator(kind, device, seed, tz.shape[1], tc.shape[1])
    opt = torch.optim.AdamW(G.net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed + 99)
    G.net.train()
    for _ in range(steps):
        i = torch.randint(0, tz.shape[0], (bs,), generator=g)
        j = torch.randint(0, az.shape[0], (bs,), generator=g)
        lt = G.loss(tz[i], tc[i]).mean()
        la = G.loss(az[j], ac[j]).mean() if aux_w > 0 else torch.zeros((), device=device)
        loss = lt + aux_w * la
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return G
