"""Convert an ORIGIN model into a standalone TorchScript module."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from runtime import load_model


def as_torch(model):
    """Return an inference-only PyTorch module that yields raw output scores."""
    import torch
    from torch import nn

    def sequential(layers):
        modules = []
        for index, (weight, bias) in enumerate(layers):
            linear = nn.Linear(*weight.shape, dtype=torch.float64)
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(weight.T.copy()))
                linear.bias.copy_(torch.from_numpy(bias.copy()))
            modules.append(linear)
            if index + 1 < len(layers):
                modules.append(nn.ReLU())
        return nn.Sequential(*modules)

    class Network(nn.Module):
        def __init__(self, raw, features, layers):
            super().__init__()
            self.register_buffer("raw_indices", torch.tensor(raw, dtype=torch.long))
            self.features = features
            self.layers = sequential(layers)

        def forward(self, data, outputs):
            parts = [data.index_select(1, self.raw_indices)]
            parts.extend(outputs[node][layer] for node, layer in self.features)
            value = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            history = []
            modules = list(self.layers)
            for index, module in enumerate(modules):
                value = module(value)
                if isinstance(module, nn.ReLU) or index + 1 == len(modules):
                    history.append(value)
            return history

    class Graph(nn.Module):
        def __init__(self, networks):
            super().__init__()
            self.networks = nn.ModuleList(Network(*network) for network in networks)

        def forward(self, data):
            data = data.to(dtype=torch.float64)
            outputs = []
            for node in self.networks:
                outputs.append(node(data, outputs))
            return outputs[-1][-1]

    return Graph(model._networks).eval()


def export_torchscript(model, path):
    import torch

    path = Path(path)
    if path.exists():
        raise ValueError(f"TorchScript output already exists: {path}")
    width = len(model.input_columns)
    probe = np.random.default_rng(0).normal(size=(3, width))
    module = as_torch(model)
    with torch.inference_mode():
        traced = torch.jit.trace(module, torch.from_numpy(probe))
        actual = traced(torch.from_numpy(probe)).numpy()
        np.testing.assert_allclose(actual, model.predict_scores(probe), atol=1e-8, rtol=1e-8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".origin-torch-") as temporary:
        stage = Path(temporary) / "model.pt"
        traced.save(str(stage))
        os.replace(stage, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="directory containing model.json and weights.npz")
    parser.add_argument("--out", required=True, help="new .pt path for the TorchScript module")
    args = parser.parse_args()
    try:
        export_torchscript(load_model(args.model), args.out)
    except (AssertionError, ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"Wrote TorchScript module to {args.out}.")


if __name__ == "__main__":
    main()
