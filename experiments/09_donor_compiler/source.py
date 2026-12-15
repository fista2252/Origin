"""Fit an independent dense donor network to each source function."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DIM, WIDTH, DONORS = 8, 224, 12


def uniform(rng, count):
    return rng.uniform(-1, 1, (count, DIM)).astype(np.float32)


def truths(x, seed):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(DIM, DONORS, 4))
    directions /= np.linalg.norm(directions, axis=0)
    p, q, r, s = np.einsum("nd,dkj->jnk", x, directions) * np.sqrt(3)
    a, b, c, d = rng.uniform(-0.6, 0.6, (4, DONORS))
    return (
        np.sin(1.30 * p + a) + 0.72 * np.tanh(1.2 * q + 0.3 * p + b)
        + 0.46 * np.sin(0.75 * r * q + c)
        + 0.44 * np.cos(1.05 * s - 0.45 * p + d)
    ).astype(np.float32)


class ParallelMLP(nn.Module):
    """Batch separate matrix multiplications without shared weights."""

    def __init__(self, members, width=WIDTH):
        super().__init__()
        layers = list(zip((DIM, width, width, width), (width, width, width, 1)))
        self.W = nn.ParameterList()
        self.B = nn.ParameterList()
        for inputs, outputs in layers:
            bound = inputs ** -0.5
            self.W.append(nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-bound, bound)))
            self.B.append(nn.Parameter(torch.empty(members, 1, outputs).uniform_(-bound, bound)))

    def forward(self, x):
        for index in range(3):
            x = F.gelu(torch.bmm(x, self.W[index]) + self.B[index], approximate="tanh")
        return (torch.bmm(x, self.W[3]) + self.B[3]).squeeze(-1)

    def scalar(self, index):
        branch = nn.Sequential(
            nn.Linear(DIM, self.W[0].shape[-1]), nn.GELU(approximate="tanh"),
            nn.Linear(self.W[1].shape[1], self.W[1].shape[-1]), nn.GELU(approximate="tanh"),
            nn.Linear(self.W[2].shape[1], self.W[2].shape[-1]), nn.GELU(approximate="tanh"),
            nn.Linear(self.W[3].shape[1], 1),
        )
        with torch.no_grad():
            for layer, weight, bias in zip(branch[::2], self.W, self.B):
                layer.weight.copy_(weight[index].T)
                layer.bias.copy_(bias[index, 0])
        return branch


def device_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(output, device):
    torch.manual_seed(8869)
    begin = time.perf_counter()
    rng = np.random.default_rng(3907)
    x = uniform(rng, 24_576)
    y = np.concatenate([truths(x, seed) for seed in (1103, 2203)], axis=1)
    mean, std = y.mean(axis=0), y.std(axis=0)
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(((y - mean) / std).T.copy()).to(device)
    device_sync(device)
    prepared = time.perf_counter() - begin
    begin = time.perf_counter()
    bank = ParallelMLP(DONORS * 2).to(device)
    initial = {name: value[:DONORS].cpu().clone() for name, value in bank.state_dict().items()}
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.002, weight_decay=0.0001)
    generator = np.random.default_rng(3209)
    for step in range(640):
        if step in (400, 560):
            optimizer.param_groups[0]["lr"] *= 0.4
        ids = torch.from_numpy(generator.integers(len(x), size=256)).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = bank(xt[ids].expand(DONORS * 2, -1, -1))
        (prediction - yt[:, ids]).square().mean().backward()
        optimizer.step()
        if (step + 1) % 160 == 0:
            print(f"source step {step + 1}/640", flush=True)
    device_sync(device)
    fitted = time.perf_counter() - begin
    xq = uniform(rng, 4_096)
    yq = (np.concatenate([truths(xq, seed) for seed in (1103, 2203)], axis=1) - mean) / std
    with torch.inference_mode():
        input_tensor = torch.from_numpy(xq).to(device)
        yhat = torch.cat([
            bank(chunk.expand(DONORS * 2, -1, -1)).T.cpu()
            for chunk in input_tensor.split(256)
        ]).numpy()
    nmse = ((yhat - yq) ** 2).mean(axis=0) / yq.var(axis=0)
    torch.save({
        "trained": {name: value.cpu() for name, value in bank.state_dict().items()},
        "random": initial, "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
    }, output / "bank.pt")
    report = {
        "source_prepare_s": prepared, "source_fit_s": fitted,
        "source_fit_includes_both_banks": True,
        "source_unique_input_observations": len(x),
        "source_scalar_labels_per_bank": len(x) * DONORS,
        "source_probe_nmse_relevant": nmse[:DONORS].tolist(),
        "source_probe_nmse_unrelated": nmse[DONORS:].tolist(),
        "source_probe_median_relevant": float(np.median(nmse[:DONORS])),
        "source_probe_median_unrelated": float(np.median(nmse[DONORS:])),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
    }
    (output / "source_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    location = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    location.mkdir(parents=True, exist_ok=True)
    train(location, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
