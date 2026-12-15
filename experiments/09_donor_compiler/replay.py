"""Verify bundled standalone models or run one on new eight-dimensional inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer(model_path, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError("inputs must have shape [n,8] and contain finite values")
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy().copy()


def verify(root):
    manifest = json.loads((root / "export_manifest.json").read_text())
    for item in manifest:
        model, probe = root / item["model"], root / item["probe"]
        if digest(model) != item["model_sha256"] or digest(probe) != item["probe_sha256"]:
            raise ValueError(f"checksum mismatch for {model.name} or its probes")
        with np.load(probe, allow_pickle=False) as arrays:
            answer = infer(model, arrays["x"])
            np.testing.assert_allclose(answer, arrays["prediction"], atol=1e-5, rtol=1e-5)
            y = arrays["y"]
            nmse = float(np.mean((answer - y) ** 2) / y.var())
            np.testing.assert_allclose(nmse, item["nmse"], atol=2e-7, rtol=1e-5)
        print(f"{model.name}  {len(answer):,} probes  NMSE {nmse:.7f}  "
              f"{item['parameters']:,} stored scalars  SHA-256 verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--model", type=Path, help="a local TorchScript model produced by this experiment")
    parser.add_argument("--inputs", type=Path, help="NPY array or NPZ with key x")
    parser.add_argument("--output", type=Path, help="write predictions to a NumPy array")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.model is None and args.inputs is None:
        verify(args.root)
        return
    if args.model is None or args.inputs is None:
        parser.error("provide --model and --inputs together")
    data = np.load(args.inputs, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            answer = infer(args.model, data["x"])
    else:
        answer = infer(args.model, data)
    if args.output:
        np.save(args.output, answer)
    else:
        print(json.dumps(answer.tolist()))


if __name__ == "__main__":
    main()
