"""Generate a standalone 5–9 classifier by solving an affine head over frozen features."""

import argparse
import copy
import math
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Features(nn.Module):
    """Retain local strokes and pooled high-level shape in a shared embedding."""

    size = 224

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(1, 16, 3, padding=1)
        self.local = nn.Conv2d(16, 24, 3, padding=1)
        self.shape = nn.Conv2d(24, 32, 3, padding=1)

    def forward(self, pixels):
        image = pixels.reshape(-1, 1, 8, 8) / 16.0
        first = F.relu(self.first(image))
        local = F.relu(self.local(first))
        shape = F.relu(self.shape(F.max_pool2d(local, 2)))
        local = F.avg_pool2d(local, 4).flatten(1)
        shape = F.avg_pool2d(shape, 2).flatten(1)
        return torch.cat((F.normalize(local), F.normalize(shape)), dim=1) / math.sqrt(2.0)


class Generated(nn.Module):
    def __init__(self, features, weight, bias):
        super().__init__()
        self.features = copy.deepcopy(features)
        self.affine = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.affine.weight.copy_(weight)
            self.affine.bias.copy_(bias)

    def forward(self, pixels):
        return self.affine(self.features(pixels))


def warp(pixels, matrix):
    images = pixels.reshape(-1, 1, 8, 8)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False).flatten(1)


def support_views(pixels):
    angle = math.radians(9.0)
    cosine, sine = math.cos(angle), math.sin(angle)
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    transforms = pixels.new_tensor([
        identity, identity, identity,
        [1, 0, -.125, 0, 1, 0], [1, 0, .125, 0, 1, 0],
        [1, 0, 0, 0, 1, -.125], [1, 0, 0, 0, 1, .125],
        [cosine, -sine, 0, sine, cosine, 0],
        [cosine, sine, 0, -sine, cosine, 0],
    ])
    return warp(pixels.repeat(len(transforms), 1), transforms.repeat_interleave(
        len(pixels), dim=0).reshape(-1, 2, 3))


def fit_affine(features, labels):
    """Center the augmented class-balanced support and solve the dual linear system."""
    z = features.numpy().astype(np.float64)
    target = np.eye(5)[labels.numpy() - 5]
    mean, intercept = z.mean(axis=0), target.mean(axis=0)
    centered = z - mean
    gram = centered @ centered.T
    penalty = max(np.diag(gram).mean(), 1e-12) * (0.10 + 0.02 * len(z))
    coef = centered.T @ np.linalg.solve(gram + penalty * np.eye(len(z)), target - intercept)
    bias = intercept - mean @ coef
    bias[intercept == 0] = -1e9
    return torch.from_numpy(coef.T.astype(np.float32)), torch.from_numpy(bias.astype(np.float32))


def averaged_support(features, pixels):
    views = features(support_views(pixels))
    return views.reshape(-1, len(pixels), views.shape[-1]).mean(dim=0)


@torch.no_grad()
def generate(features, pixels, labels):
    averaged = averaged_support(features, pixels)
    return Generated(features, *fit_affine(averaged, labels)).eval()


@torch.no_grad()
def generate_lda(features, pixels, labels, source_features):
    from donor_lda import fit

    averaged = averaged_support(features, pixels).numpy()
    source_features = np.asarray(source_features)
    if (source_features.ndim != 2 or source_features.shape[0] == 0
            or source_features.shape[1] != averaged.shape[1] or not np.isfinite(source_features).all()):
        raise ValueError("Expected a finite source feature bank that matches the donor encoder.")
    one_hot = np.eye(5)[labels.numpy() - 5]
    weights, bias = fit(averaged, one_hot, source_features)
    bias[one_hot.sum(axis=0) == 0] = -1e9
    return Generated(features, torch.from_numpy(weights.T).float(), torch.from_numpy(bias).float()).eval()


def load_donor(path):
    features = Features().eval()
    features.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return features


def save_model(model, path):
    script = torch.jit.freeze(torch.jit.trace(model, torch.zeros(2, 64), check_trace=False))
    script.save(str(path))


def read_pixels(path, labeled):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    if not len(data) or data.shape[1] not in ({65} if labeled else {64, 65}):
        raise ValueError("Expected a headed CSV with 64 feature columns and an optional target column.")
    pixels = data[:, :64]
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 16:
        raise ValueError("Pixel values must be finite and in the interval [0, 16].")
    labels = data[:, 64] if labeled else None
    if labeled and (not np.isin(labels, np.arange(5, 10)).all() or len(np.unique(labels)) < 2):
        raise ValueError("Support requires at least two distinct integer digit labels from 5 through 9.")
    return torch.from_numpy(pixels.copy()), labels


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("build")
    build.add_argument("--donor", type=Path, required=True)
    build.add_argument("--support", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--opus-prior", type=Path, help="Use LDA with this donor's saved source feature bank.")
    predict = modes.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "build":
        pixels, labels = read_pixels(args.support, labeled=True)
        donor = load_donor(args.donor)
        targets = torch.from_numpy(labels.astype(np.int64))
        if args.opus_prior:
            model = generate_lda(donor, pixels, targets, np.load(args.opus_prior, allow_pickle=False))
        else:
            model = generate(donor, pixels, targets)
        save_model(model, args.output)
    else:
        pixels, _ = read_pixels(args.input, labeled=False)
        model = torch.jit.load(str(args.model), map_location="cpu")
        with torch.inference_mode():
            scores = torch.cat([model(batch) for batch in pixels.split(256)]).numpy()
        result = np.column_stack((scores.argmax(axis=1) + 5, scores))
        np.savetxt(args.output, result, delimiter=",", comments="",
                   header="prediction,score_5,score_6,score_7,score_8,score_9",
                   fmt=["%d", *["%.9g"] * 5])


if __name__ == "__main__":
    main()
