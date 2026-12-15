"""Select donor computation and write a single independent TorchScript model."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn

from source import DONORS, DIM, ParallelMLP


def term_groups(indices):
    return tuple(
        tuple(term) for degree in range(1, len(indices) + 1)
        for term in itertools.combinations(indices, degree)
    )


def candidates(count):
    return [
        (ids, tuple(term_groups(group) for group in ids))
        for arity in (1, 2, 3)
        for ids in (tuple(itertools.combinations(range(count), arity)),)
        if ids
    ]


def features(z, terms):
    return np.stack([z[:, term].prod(axis=1) for term in terms], axis=-1)


def solve(z, y, specifications):
    n = len(y)
    best = (float("inf"), (), (), float(y.mean()), np.zeros(0))
    yc = y - y.mean()
    for ids, terms in specifications:
        by_column = [
            np.prod(z[:, np.asarray(column)], axis=2).T
            for column in zip(*terms)
        ]
        feats = np.stack(by_column, axis=-1)
        mean = feats.mean(axis=1)
        std = np.maximum(feats.std(axis=1), 1e-12)
        norm = (feats - mean[:, None]) / std[:, None]
        norm_t = norm.swapaxes(1, 2)
        gram = norm_t @ norm + 0.001 * n * np.eye(norm.shape[-1])
        influence = np.linalg.solve(gram, norm_t)
        beta = influence @ yc
        fit = np.einsum("cnp,cp->cn", norm, beta)
        h = np.einsum("cnp,cpn->cn", norm, influence) + 1 / n
        loo = np.mean(((fit - yc) / np.maximum(1 - h, 1e-9)) ** 2, axis=1)
        scores = loo * (1 + 0.12 * (norm.shape[-1] - 1))
        selected = int(scores.argmin())
        if scores[selected] < best[0]:
            coef = beta[selected] / std[selected]
            best = (scores[selected], ids[selected], terms[selected],
                    float(y.mean() - mean[selected] @ coef), coef)
    return best[1:]


def predict(z, solution):
    _, terms, intercept, coef = solution
    return intercept + features(z, terms) @ coef if terms else np.full(len(z), intercept)


class Standalone(nn.Module):
    def __init__(self, bank, solution):
        super().__init__()
        indices, terms, intercept, coef = solution
        self.branches = nn.ModuleList(bank.scalar(index) for index in indices)
        positions = {index: column + 1 for column, index in enumerate(indices)}
        padded = [[positions[i] for i in term] + [0] * (3 - len(term)) for term in terms]
        self.register_buffer("terms", torch.tensor(padded, dtype=torch.int64).reshape(-1, 3))
        self.coef = nn.Parameter(torch.tensor(coef, dtype=torch.float32), requires_grad=False)
        self.intercept = nn.Parameter(torch.tensor(intercept, dtype=torch.float32), requires_grad=False)
        self.requires_grad_(False)

    def forward(self, x):
        columns = [torch.ones_like(x[:, 0])]
        for branch in self.branches:
            columns.append(branch(x).squeeze(1))
        z = torch.stack(columns, dim=1)
        terms = z[:, self.terms].prod(dim=2)
        return terms @ self.coef + self.intercept


def load_banks(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    banks = {}
    for name, offset in (("trained", 0), ("unrelated", DONORS), ("random", 0)):
        net = ParallelMLP(DONORS)
        weights = saved["random" if name == "random" else "trained"]
        net.load_state_dict({k: v[offset:offset + DONORS] for k, v in weights.items()})
        banks[name] = net.eval()
    return banks, saved["mean"].numpy(), saved["std"].numpy()


def responses(bank, inputs):
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))
        return bank(x.expand(DONORS, -1, -1)).T.numpy().astype(np.float64)


def save_model(model, path):
    model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.zeros(17, DIM), check_trace=True)
        torch.jit.save(traced, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("support", type=Path, help="NPZ with x [n,8] and y [n]")
    parser.add_argument("output", type=Path, help="path for the standalone TorchScript model")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.support, allow_pickle=False) as support:
        x, y = support["x"].astype(np.float32), support["y"].astype(np.float64)
    if x.ndim != 2 or x.shape != (len(y), DIM) or y.ndim != 1 or len(y) < 8:
        parser.error("support must have x [n,8], y [n] and at least eight points")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        parser.error("support must have finite values")
    banks, _, _ = load_banks(args.bank)
    bank = banks["trained"]
    solution = solve(responses(bank, x), y, candidates(DONORS))
    model = Standalone(bank, solution)
    save_model(model, args.output)
    print("Selected donor IDs", solution[0])
    print("Stored scalar coefficients", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
