"""Train the auxiliary model and compare frozen methods on held-out digits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from build import HERE, compile_group
from predict import score


CODES = np.array([
    [1, 1, 0, 0, 0, 1, 1],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0],
    [0, 0, 0, 1, 1, 1, 1],
    [1, 1, 1, 0, 0, 0, 0],
    [1, 0, 1, 0, 1, 0, 1],
    [0, 0, 1, 1, 1, 0, 0],
    [1, 1, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1],
], dtype=np.float32)

GROUPS = {
    "primes": [2, 3, 5, 7],
    "low_0_to_4": [0, 1, 2, 3, 4],
    "arbitrary": [0, 2, 3, 6, 8],
    **{f"digit_{digit}": [digit] for digit in range(10)},
}


class Network(nn.Module):
    def __init__(self, direct_control):
        super().__init__()
        self.input = nn.Linear(64, 96)
        self.hidden = nn.Linear(96, 48)
        self.binary = nn.Linear(48, 7)
        self.digit = nn.Linear(48, 10) if direct_control else None

    def forward(self, x):
        features = self.hidden(self.input(x).relu()).relu()
        digit = self.digit(features) if self.digit is not None else None
        return self.binary(features), digit


def train(features, labels, epochs, direct_control):
    start = perf_counter()
    torch.manual_seed(2026)
    model = Network(direct_control)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    pixels = torch.from_numpy(features)
    digit_labels = torch.from_numpy(labels)
    bits = torch.from_numpy(CODES[labels])
    generator = torch.Generator().manual_seed(1720)
    for _ in range(epochs):
        for index in torch.randperm(len(pixels), generator=generator).split(96):
            optimizer.zero_grad()
            binary_logits, digit_logits = model(pixels[index])
            loss = nn.functional.binary_cross_entropy_with_logits(binary_logits, bits[index])
            if direct_control:
                loss = loss + nn.functional.cross_entropy(digit_logits, digit_labels[index])
            loss.backward()
            optimizer.step()
    return model.eval(), perf_counter() - start


def split_rows(labels):
    rng = np.random.default_rng(2026)
    train_rows, test_rows = [], []
    for digit in range(10):
        rows = rng.permutation(np.flatnonzero(labels == digit))
        count = round(0.25 * len(rows))
        test_rows.extend(rows[:count])
        train_rows.extend(rows[count:])
    return np.sort(train_rows), np.sort(test_rows)


def retrieval(train_x, train_y, test_x):
    distance = ((test_x[:, None, :] - train_x[None, :, :]) ** 2).sum(axis=2)
    return train_y[distance.argmin(axis=1)]


def binary_metrics(truth, prediction):
    return {
        "accuracy": float((truth == prediction).mean()),
        "balanced_accuracy": float((prediction[truth].mean() + (~prediction[~truth]).mean()) / 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out-dir", default=HERE, type=Path)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = np.loadtxt(args.data, delimiter=",", dtype=np.float32)
    x, y = rows[:, :64] / 16, rows[:, 64].astype(np.int64)
    train_rows, test_rows = split_rows(y)
    source, source_seconds = train(x[train_rows], y[train_rows], args.epochs, False)
    parameters = {}
    for index, layer in enumerate((source.input, source.hidden, source.binary)):
        parameters[f"w{index}"] = layer.weight.detach().numpy().T
        parameters[f"b{index}"] = layer.bias.detach().numpy()
    source_path = args.out_dir / "source.npz"
    np.savez_compressed(source_path, codes=CODES, **parameters)
    np.save(args.out_dir / "test_rows.npy", test_rows)
    print(f"Trained source in {source_seconds:.2f} s on {len(train_rows)} images", flush=True)
    direct, direct_seconds = train(x[train_rows], y[train_rows], args.epochs, True)
    with torch.no_grad():
        test_x = torch.from_numpy(x[test_rows])
        aux = source(test_x)[0].numpy()
        direct_digits = direct(test_x)[1].numpy().argmax(axis=1)
    signed = 2 * CODES - 1
    code_scores = aux @ signed.T
    code_digits = code_scores.argmax(axis=1)
    start = perf_counter()
    retrieved_digits = retrieval(x[train_rows], y[train_rows], x[test_rows])
    retrieval_seconds = perf_counter() - start
    truth_digits = y[test_rows]
    rng = np.random.default_rng(717)
    permutations = []
    while len(permutations) < 32:
        permutation = rng.permutation(10)
        if np.all(permutation != np.arange(10)):
            permutations.append(permutation)
    shuffled_digits = np.stack([code_scores[:, permutation].argmax(axis=1) for permutation in permutations])
    groups = {}
    partitions = [set(np.flatnonzero(bit)) for bit in CODES.T]
    with TemporaryDirectory(dir=args.out_dir) as folder:
        for name, positive in GROUPS.items():
            negative = sorted(set(range(10)) - set(positive))
            assert set(positive) not in partitions and set(negative) not in partitions
            compiled_path = Path(folder) / f"{name}.npz"
            start = perf_counter()
            count = compile_group(source_path, positive, compiled_path)
            compile_seconds = perf_counter() - start
            margins = score(compiled_path, rows[test_rows, :64])
            expected = code_scores[:, positive].max(axis=1) - code_scores[:, negative].max(axis=1)
            assert np.allclose(margins, expected, atol=0.00005), name
            assert np.array_equal(margins >= 0, expected >= 0), name
            truth = np.isin(truth_digits, positive)
            shuffled_metrics = [binary_metrics(truth, np.isin(digits, positive)) for digits in shuffled_digits]
            groups[name] = {
                "positive": positive,
                "test_positive": int(truth.sum()),
                "compiled": binary_metrics(truth, margins >= 0),
                "direct_digit_head": binary_metrics(truth, np.isin(direct_digits, positive)),
                "pixel_1nn": binary_metrics(truth, np.isin(retrieved_digits, positive)),
                "shuffled_code_mean": {
                    key: float(np.mean([metrics[key] for metrics in shuffled_metrics]))
                    for key in shuffled_metrics[0]
                },
                "margin_max_error": float(np.max(np.abs(expected - margins))),
                "compile_ms": 1000 * compile_seconds,
                "parameters": count,
                "bytes": compiled_path.stat().st_size,
            }
    cost = {
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "binary_label_assignments": len(train_rows) * CODES.shape[1],
        "cpu_threads": 1,
        "epochs": args.epochs,
        "source_train_seconds": source_seconds,
        "source_parameters": sum(parameter.numel() for parameter in source.parameters()),
        "source_bytes": source_path.stat().st_size,
        "direct_train_seconds": direct_seconds,
        "direct_parameters_including_auxiliary": sum(parameter.numel() for parameter in direct.parameters()),
        "retrieval_batch_seconds": retrieval_seconds,
        "retrieval_reference_bytes_float32_and_int64": x[train_rows].nbytes + y[train_rows].nbytes,
    }
    metrics = {
        "cost": cost,
        "source_positive_partitions": [sorted(int(digit) for digit in part) for part in partitions],
        "minimum_code_distance": int(np.min(np.count_nonzero(CODES[:, None] != CODES[None, :], axis=2) + 7 * np.eye(10))),
        "auxiliary_bit_accuracy": ((aux >= 0) == CODES[truth_digits]).mean(axis=0).tolist(),
        "top1": {"code": float((code_digits == truth_digits).mean()), "direct": float((direct_digits == truth_digits).mean()), "pixel_1nn": float((retrieved_digits == truth_digits).mean())},
        "groups": groups,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for name, result in groups.items():
        print(f"{name:12}  balanced accuracy {result['compiled']['balanced_accuracy']:.3f}  "
              f"direct {result['direct_digit_head']['balanced_accuracy']:.3f}  "
              f"retrieval {result['pixel_1nn']['balanced_accuracy']:.3f}  "
              f"shuffled {result['shuffled_code_mean']['balanced_accuracy']:.3f}")


if __name__ == "__main__":
    main()
