"""Episodic, support-conditioned sparse weight generation for ORIGIN."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from inference import predict as numpy_inference


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'compiler'))
from bench import primitives, tasks


class Donor(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 8))


class PolynomialDonor(nn.Module):
    def __init__(self, powers, weights):
        super().__init__()
        self.register_buffer('powers', torch.as_tensor(powers).long())
        self.register_buffer('donor_weights', torch.as_tensor(weights).float())
        self.degree = int(self.powers.max())

    def forward(self, x):
        pieces = [torch.ones_like(x), x]
        for d in range(2, self.degree + 1):
            pieces.append(((2 * d - 1) * x * pieces[-1] - (d - 1) * pieces[-2]) / d)
        normalized = [v * (2 * d + 1) ** .5 for d, v in enumerate(pieces)]
        vandermonde = torch.stack(normalized, dim=-1)
        basis = vandermonde[..., 0, self.powers[:, 0]]
        for axis in range(1, self.powers.shape[-1]):
            basis = basis * vandermonde[..., axis, self.powers[:, axis]]
        return basis @ self.donor_weights

    def parameter_count(self):
        return self.donor_weights.numel()


def train_donor(device, steps):
    rng = np.random.default_rng(471)
    x = rng.uniform(-1, 1, (16000, 4))
    valx = rng.uniform(-1, 1, (2048, 4))
    y, valy = np.asarray(primitives(x)), np.asarray(primitives(valx))
    tx, ty, vx, vy = [torch.tensor(a, dtype=torch.float32, device=device) for a in (x, y, valx, valy)]
    donor = Donor().to(device)
    opt = torch.optim.AdamW(donor.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    var = ty.var(dim=0).clamp_min(.001)
    for step in range(steps):
        rows = torch.randint(len(x), (256,), device=device)
        loss = ((donor(tx[rows]) - ty[rows]).square() / var).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    donor.eval().requires_grad_(False)
    error = ((donor(vx) - vy).square().mean(0) / vy.var(0)).cpu().numpy().tolist()
    return donor, error


def features(d, x):
    values = d(x)
    row, col = torch.triu_indices(values.shape[-1], values.shape[-1], offset=0, device=x.device)
    return torch.cat((values, values[..., row] * values[..., col]), dim=-1)


def fit_ridge(a, y, prior, ridge):
    # Dual solve costs O(n^3); use a diagonal Gaussian weight prior in feature space.
    weighted = a * prior.unsqueeze(-2)
    gram = weighted @ a.transpose(-1, -2)
    eye = torch.eye(a.shape[-2], device=a.device, dtype=a.dtype)
    dual = torch.linalg.solve(gram + ridge * eye, y)
    return weighted.transpose(-1, -2) @ dual


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 16),
                                 nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def fit(self, s, y, mode):
        origin = s.mean(dim=-2, keepdim=True)
        sigma = s.std(dim=-2, keepdim=True, correction=0).clamp_min(.01)
        s = (s - origin) / sigma
        center = y.mean(dim=-2, keepdim=True)
        scale = y.std(dim=-2, keepdim=True, correction=0).clamp_min(.01)
        y = (y - center) / scale
        corr = (s * y).mean(dim=-2).abs()
        typ = (torch.arange(s.shape[-1], device=s.device) >= 8).to(s.dtype).expand_as(corr)
        w = fit_ridge(s, y, torch.ones_like(corr), 0.30)
        if mode != 'ridge':
            for step in range(3):
                residual = y - s @ w
                res_corr = (s * residual).mean(dim=-2).abs()
                magnitude = w.squeeze(-1).abs()
                prior = (.025 + 2 * magnitude).square().clamp(.001, 4.)
                if mode == 'learned':
                    summary = torch.stack((magnitude.clamp_min(.001).log(), corr,
                                           res_corr, typ, torch.full_like(corr, step * .5)), dim=-1)
                    prior = (prior * (3 * self.net(summary).squeeze(-1).tanh()).exp()).clamp(.0002, 10.)
                w = fit_ridge(s, y, prior, 0.045)
        w = w * scale / sigma.transpose(-1, -2)
        return w, center - origin @ w


def inverse(y):
    return y.clamp(-.99999, .99999).atanh()


def tensors(bank, donor, device, query=1024):
    columns = [np.stack([t[key][:query] if key in ('xt', 'yt') else t[key]
                         for t in bank]) for key in ('x', 'y', 'xt', 'yt')]
    x, y, q, yt = [torch.tensor(v, dtype=torch.float32, device=device) for v in columns]
    # Avoid materializing all polynomial columns for a whole task batch at once.
    return (torch.cat([features(donor, batch) for batch in x.split(16)]), y,
            torch.cat([features(donor, batch) for batch in q.split(16)]), yt)


def choose_link(gate, s, y, mode):
    # Isolate the validation fold before generating a prior or readout.
    k = 4
    masks = torch.arange(s.shape[-2], device=s.device).view(k, -1)
    fit_rows = torch.stack([masks[torch.arange(k) != fold].flatten() for fold in range(k)])
    trainx, valx = s[fit_rows], s[masks]
    trainy, valy = y[fit_rows], y[masks]
    bothx = trainx.repeat(2, 1, 1)
    bothy = torch.cat((trainy, inverse(trainy)), dim=0)
    w, b = gate.fit(bothx, bothy, mode)
    straight, curved = (valx.repeat(2, 1, 1) @ w + b).chunk(2, dim=0)
    score0 = (straight - valy).square().mean().item()
    score1 = (curved.tanh() - valy).square().mean().item()
    return bool(y.abs().max().item() < 1 and score1 < score0)


def train_gate(donor, device, steps):
    # Train solely with support and query portions of upstream training episodes.
    banks = [tasks('train', seed) for seed in (13, 31, 53, 79, 91, 127, 151, 181)]
    bank = [episode for episodes in banks for episode in episodes]
    X, Y, Q, T = tensors(bank, donor, device, query=48)
    gate = Gate().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=.003)
    logs = []
    for step in range(steps):
        rows = torch.randint(len(bank), (32,), device=device)
        x, y, q, t = X[rows], Y[rows], Q[rows], T[rows]
        applicable = (y.abs().amax((-1, -2)) < 1) & (t.abs().amax((-1, -2)) < 1)
        w0, b0 = gate.fit(x, y, 'learned')
        w1, b1 = gate.fit(x, inverse(y), 'learned')
        p0, p1 = q @ w0 + b0, (q @ w1 + b1).tanh()
        denom = t.var(dim=-2, correction=0).squeeze(-1).clamp_min(.001)
        loss0 = ((p0 - t).square().mean(dim=(-1, -2)) / denom)
        loss1 = ((p1 - t).square().mean(dim=(-1, -2)) / denom)
        # Target behavior determines which link to optimize. No operation labels enter the model.
        loss = torch.where(applicable, torch.minimum(loss0, loss1) + .03 * loss0, loss0).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(gate.parameters(), 2.)
        opt.step()
        if step % 50 == 0:
            logs.append([step, float(loss.detach().item())])
    return gate.eval().requires_grad_(False), logs, len(bank)


def kernel(dsq, length):
    return (1 + dsq / (2 * length ** 2)).reciprocal()


def kernel_regression(s, y):
    distance = torch.cdist(s, s).square()
    eye = torch.eye(s.shape[-2], device=s.device, dtype=s.dtype)
    bias = y.mean()
    length = distance[distance > 0].median().sqrt() * .50
    dual = torch.linalg.solve(kernel(distance, length) + .002 * eye, y - bias)
    return dual, bias, length


def export(file, donor, head, intercept, link):
    weights = {k: v.detach().cpu().numpy() for k, v in donor.state_dict().items()}
    np.savez(file, **weights, head=head.cpu().numpy(), intercept=intercept.cpu().numpy(), link=link)


def load_generator(path, device='cpu'):
    """Restore the frozen generator and its donor bank for new support sets."""
    frozen = torch.load(path, map_location=device, weights_only=True)
    state = frozen['donor']
    if 'powers' in state:
        donor = PolynomialDonor(state['powers'].cpu(), state['donor_weights'].cpu())
    else:
        donor = Donor()
    donor = donor.to(device).eval().requires_grad_(False)
    gate = Gate().to(device).eval().requires_grad_(False)
    donor.load_state_dict(state)
    gate.load_state_dict(frozen['gate'])
    return donor, gate, frozen['training']


@torch.inference_mode()
def generate(donor, gate, x, y, mode='learned'):
    """Generate the readout from only the 32 labeled support examples."""
    device = gate.net[0].weight.device
    sx = torch.as_tensor(x, dtype=torch.float32, device=device)
    sy = torch.as_tensor(y, dtype=torch.float32, device=device)
    s = features(donor, sx)
    link = choose_link(gate, s, sy, mode)
    w, b = gate.fit(s, inverse(sy) if link else sy, mode)
    return w, b, link


def evaluate(args, donor, gate, suffix):
    device = torch.device('cpu')
    donor = donor.to(device)
    gate = gate.to(device)
    records = []
    reload_error = None
    with torch.inference_mode():
        for seed in args.seeds:
            bank = tasks(args.split, seed)
            X, Y, Q, T = tensors(bank, donor, device)
            for k, task in enumerate(bank):
                s, y, q, t = X[k], Y[k], Q[k], T[k]
                sx = torch.from_numpy(np.asarray(task['x'], dtype=np.float32))
                qx = torch.from_numpy(np.asarray(task['xt'], dtype=np.float32))
                start = time.perf_counter_ns()
                dual, bias, length = kernel_regression(sx, y)
                milliseconds = (time.perf_counter_ns() - start) / 1e6
                plain = kernel(torch.cdist(qx, sx).square(), length) @ dual + bias
                nmse = (plain - t).square().mean().item() / max(1e-12, t.var(correction=0).item())
                records.append(dict(seed=seed, id=task['id'], op=task['op'], method='kernel',
                                    nmse=nmse, fit_ms=milliseconds, tanh=False))
                for method in ('ridge', 'fixed', 'learned'):
                    start = time.perf_counter_ns()
                    w, b, link = generate(donor, gate, sx, y, method)
                    milliseconds = (time.perf_counter_ns() - start) / 1e6
                    prediction = q @ w + b
                    if link:
                        prediction = prediction.tanh()
                    nmse = (prediction - t).square().mean().item() / max(1e-12, t.var(correction=0).item())
                    records.append(dict(seed=seed, id=task['id'], op=task['op'], method=method,
                                        nmse=nmse, fit_ms=milliseconds, tanh=link))
                    if method == 'learned' and task['op'] == 'tanh' and reload_error is None:
                        file = HERE / f'{suffix}_generated.npz'
                        export(file, donor, w, b, link)
                        reload_error = float(np.max(np.abs(numpy_inference(file, task['xt'])
                                                            - prediction.numpy())))
                        assert reload_error < 2e-5, reload_error
    return records, reload_error


def summaries(records):
    result = {}
    for mode in ('kernel', 'ridge', 'fixed', 'learned'):
        result[mode] = {}
        for group in ('all', 'sum', 'product', 'tanh'):
            subset = [r for r in records if r['method'] == mode and (r['op'] == group or group == 'all')]
            error = np.array([r['nmse'] for r in subset])
            result[mode][group] = dict(nepisodes=len(error), mean_nmse=error.mean(),
                                       median_nmse=np.median(error), within_001=(error <= .01).mean(),
                                       within_01=(error <= .1).mean(),
                                       median_ms=np.median([r['fit_ms'] for r in subset]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--donor-steps', default=1400, type=int)
    parser.add_argument('--gate-steps', default=550, type=int)
    parser.add_argument('--seeds', default=[101, 202, 303], nargs='+', type=int)
    parser.add_argument('--name', default='meta')
    parser.add_argument('--split', required=True, choices=('validation', 'test', 'fresh'))
    parser.add_argument('--load', type=Path)
    parser.add_argument('--donor', choices=('mlp', 'polynomial'), default='mlp')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(611)
    device = torch.device(args.device)
    if args.load:
        donor, gate, training = load_generator(args.load, device)
    else:
        start = time.perf_counter()
        if args.donor == 'polynomial':
            from compiler import fit_donors

            bank = fit_donors(primitives)
            donor = PolynomialDonor(bank['powers'], bank['donor_weights']).to(device)
            vx = np.random.default_rng(540).uniform(-1, 1, (2048, 4))
            vy = primitives(vx)
            observed = donor(torch.tensor(vx, dtype=torch.float32, device=device)).cpu().numpy()
            donor_nmse = (np.square(observed - vy).mean(axis=0) / vy.var(axis=0)).tolist()
            donor_inputs = 12 ** 4
        else:
            donor, donor_nmse = train_donor(device, args.donor_steps)
            donor_inputs = 16000
        donor_seconds = time.perf_counter() - start
        print('Donor complete', round(donor_seconds, 3), donor_nmse, flush=True)
        start = time.perf_counter()
        gate, logs, n_train = train_gate(donor, device, args.gate_steps)
        train_seconds = time.perf_counter() - start
        training = dict(donor_nmse=donor_nmse, donor_fit_seconds=donor_seconds,
                        gate_fit_seconds=train_seconds, donor_training_inputs=donor_inputs,
                        donor_training_labels=donor_inputs * 8, gate_training_episodes=n_train,
                        gate_labels_per_episode=80, optimization_trace=logs)
        torch.save({'donor': donor.state_dict(), 'gate': gate.state_dict(),
                    'training': training}, HERE / f'{args.name}_upstream.pt')
        print('Training complete', round(train_seconds, 3), logs, flush=True)
    records, reload_error = evaluate(args, donor, gate, args.name)
    with (HERE / f'{args.name}_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    donor_size = donor.parameter_count() if isinstance(donor, PolynomialDonor) else sum(p.numel() for p in donor.parameters())
    report = dict(**training, donor_parameters=donor_size,
                  gate_parameters=sum(p.numel() for p in gate.parameters()),
                  head_parameters=45, reload_max_abs_error=reload_error,
                  config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  aggregate=summaries(records))
    (HERE / f'{args.name}_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
