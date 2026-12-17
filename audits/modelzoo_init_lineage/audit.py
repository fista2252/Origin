#!/usr/bin/env python3
"""Reconstruct the published ModelZoo CNN-s initializer and compare seed hashes.

This is a safe source transcription: it does not import upstream project code,
download archives, load checkpoints, or execute external model code.
"""
import argparse
import hashlib
import json
import platform

import numpy as np
import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.module_list = nn.ModuleList([
            nn.Conv2d(1, 8, 5), nn.MaxPool2d(2, 2), nn.Tanh(),
            nn.Conv2d(8, 6, 5), nn.MaxPool2d(2, 2), nn.Tanh(),
            nn.Conv2d(6, 4, 2), nn.Tanh(), nn.Flatten(),
            nn.Linear(3 * 3 * 4, 20), nn.Tanh(), nn.Linear(20, 10),
        ])
        for module in self.module_list:
            if type(module) in (nn.Linear, nn.Conv2d):
                nn.init.uniform_(module.weight)
                module.bias.data.fill_(0.01)

    def forward(self, x):
        for module in self.module_list:
            x = module(x)
        return x


def initialized_state_hash(seed: int) -> tuple[str, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN()
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    count = sum(parameter.numel() for parameter in model.parameters())
    return digest.hexdigest(), count


def run(seeds):
    torch.set_num_threads(1)
    records = []
    for seed in seeds:
        mnist_hash, count = initialized_state_hash(seed)
        fashion_hash, count2 = initialized_state_hash(seed)
        records.append({
            "seed": seed,
            "mnist_initial_state_sha256": mnist_hash,
            "fashion_mnist_initial_state_sha256": fashion_hash,
            "same_seed_equal": mnist_hash == fashion_hash,
            "parameter_count": count,
            "count_consistent": count == count2,
        })
    hashes = [r["mnist_initial_state_sha256"] for r in records]
    return {
        "scope": "deterministic initializer reconstruction only; not trained checkpoints",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "CPU",
            "torch_threads": torch.get_num_threads(),
        },
        "seeds": seeds,
        "same_seed_pairs_equal": all(r["same_seed_equal"] for r in records),
        "distinct_seeds_distinct_hashes": len(set(hashes)) == len(hashes),
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    result = run([1, 2, 3, 42, 999, 1000])
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))
