"""Train, assemble, and evaluate latent-to-RGB generators on held-out pairs."""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from generate import LATENT_SIZE, write_png


HERE = Path(__file__).resolve().parent
DATA_CHECKSUM = "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22"
DIGITS = 10
STYLES = 5
HIDDEN = 144
SIZE = 8
PALETTE = torch.tensor([[.88, .29, .20], [.25, .82, .40], [.25, .52, .94],
                        [.92, .79, .25], [.77, .31, .88]])
BACKGROUND = torch.tensor([.055, .065, .080])
# The synthetic reference process adds a style-specific one-pixel stroke echo.
ECHO_INDEX = torch.tensor([3, 5, 1, 7, 8])
ECHO_AMOUNT = torch.tensor([.28, .24, .32, .34, .31])


def load_data(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_CHECKSUM
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    assert data.shape == (1797, 65)
    return torch.from_numpy(data[:, :64] / 16), torch.tensor(data[:, 64], dtype=torch.long)


def split_data(labels, seed):
    rng = np.random.default_rng(seed)
    splits = {name: [] for name in ("source", "judge", "reference")}
    for digit in range(DIGITS):
        ids = rng.permutation(np.flatnonzero(labels.numpy() == digit))
        source_end = round(.59 * len(ids))
        judge_end = round(.81 * len(ids))
        for part, selected in zip(splits, (ids[:source_end], ids[source_end:judge_end], ids[judge_end:])):
            splits[part].extend(map(int, selected))
    assert len(set().union(*map(set, splits.values()))) == sum(map(len, splits.values())) == len(labels)
    return {key: torch.tensor(value) for key, value in splits.items()}


def patches(grayscale):
    return F.unfold(grayscale.reshape(-1, 1, SIZE, SIZE), 3, padding=1).transpose(1, 2)


def procedural(grayscale, style, use_echo=True):
    alpha = ECHO_AMOUNT[style, None]
    strength = grayscale
    if use_echo:
        pointers = ECHO_INDEX[style, None, None].expand(-1, SIZE * SIZE, 1)
        echo = patches(grayscale).gather(2, pointers).squeeze(2)
        strength = grayscale * (1 - alpha) + echo * alpha
    return (BACKGROUND + strength.unsqueeze(-1) * PALETTE[style, None, :]).clamp(0, 1)


def render_examples(x, labels, ids, admitted, rng, noise=0.007):
    source = ids.repeat_interleave(STYLES)
    styles = torch.arange(STYLES).repeat(len(ids))
    keep = admitted[labels[source], styles]
    source, styles = source[keep], styles[keep]
    rgb = procedural(x[source], styles)
    rgb = (rgb + noise * torch.randn(rgb.shape, generator=rng)).clamp(0, 1)
    return rgb, labels[source], styles, source


def condition(digit, style=None):
    digit_code = F.one_hot(digit, DIGITS).float()
    if style is None:
        return digit_code
    return torch.cat((digit_code, F.one_hot(style, STYLES).float()), dim=1)


class VAE(nn.Module):
    def __init__(self, features, codes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features + codes, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, 2 * LATENT_SIZE))
        self.decoder = nn.Sequential(nn.Linear(LATENT_SIZE + codes, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, features))

    def forward(self, samples, codes, rng):
        mean, log_variance = self.encoder(torch.cat((samples, codes), dim=1)).chunk(2, dim=1)
        log_variance = log_variance.clamp(-12, 6)
        latent = mean + torch.randn(mean.shape, generator=rng) * (.5 * log_variance).exp()
        logits = self.decoder(torch.cat((latent, codes), dim=1))
        divergence = -.5 * (1 + log_variance - mean.square() - log_variance.exp()).mean()
        return F.binary_cross_entropy_with_logits(logits, samples) + .018 * divergence


def train_vae(samples, codes, seed, epochs):
    start = perf_counter()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 3)
    model = VAE(samples.shape[1], codes.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    for _ in range(epochs):
        for batch in torch.randperm(len(samples), generator=rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = model(samples[batch], codes[batch], rng)
            loss.backward()
            optimizer.step()
    return model.eval(), perf_counter() - start


def train_styles(grayscale, rgb, style):
    start = perf_counter()
    design = patches(grayscale).double()
    design = torch.cat((design, torch.ones_like(design[:, :, :1])), dim=2)
    fitted = []
    for current in range(STYLES):
        selected = style == current
        inputs = design[selected].flatten(0, 1)
        targets = rgb[selected].flatten(0, 1).double()
        regularized_gram = inputs.T @ inputs + .01 * torch.eye(inputs.shape[1])
        fitted.append(torch.linalg.solve(regularized_gram, inputs.T @ targets).float())
    return fitted, perf_counter() - start


def fit_shared_rgb_judge(rgb, digits, styles, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 2)
    model = nn.Sequential(nn.Flatten(), nn.Linear(SIZE * SIZE * 3, 128), nn.ReLU(),
                          nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, DIGITS + STYLES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(42):
        for batch in torch.randperm(len(rgb), generator=rng).split(96):
            optimizer.zero_grad(set_to_none=True)
            answer = model(rgb[batch])
            loss = (F.cross_entropy(answer[:, :DIGITS], digits[batch])
                    + F.cross_entropy(answer[:, DIGITS:], styles[batch]))
            loss.backward()
            optimizer.step()
    return model.eval()


def normalized_brightness(rgb):
    signal = (rgb - BACKGROUND).clamp_min(0).sum(2)
    return signal / signal.max(1, keepdim=True).values.clamp_min(1e-6)


def chromaticity(rgb):
    signal = (rgb - BACKGROUND).clamp_min(0).sum(1)
    return signal / signal.sum(1, keepdim=True).clamp_min(1e-6)


class FactorizedJudge(nn.Module):
    def __init__(self, color_prototypes):
        super().__init__()
        self.digit_head = nn.Sequential(nn.Linear(SIZE * SIZE, 96), nn.ReLU(),
                                        nn.Linear(96, 56), nn.ReLU(), nn.Linear(56, DIGITS))
        self.register_buffer("color_prototypes", color_prototypes)

    def forward(self, rgb):
        digit_answer = self.digit_head(normalized_brightness(rgb))
        color_answer = -torch.cdist(chromaticity(rgb), self.color_prototypes)
        return torch.cat((digit_answer, color_answer), dim=1)


def fit_factorized_judge(rgb, digits, styles, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 2)
    brightness = normalized_brightness(rgb)
    chroma = chromaticity(rgb)
    prototypes = torch.stack([chroma[styles == style].mean(0) for style in range(STYLES)])
    model = FactorizedJudge(prototypes)
    optimizer = torch.optim.AdamW(model.digit_head.parameters(), lr=.003)
    for _ in range(48):
        for batch in torch.randperm(len(rgb), generator=rng).split(96):
            optimizer.zero_grad(set_to_none=True)
            answer = model.digit_head(brightness[batch])
            loss = F.cross_entropy(answer, digits[batch])
            loss.backward()
            optimizer.step()
    return model.eval()


class FixedGenerator(nn.Module):
    def __init__(self, decoder, digit, coefficients):
        super().__init__()
        self.decoder = copy.deepcopy(decoder)
        first = self.decoder[0]
        self.decoder[0] = nn.Linear(LATENT_SIZE, first.out_features)
        self.style = nn.Conv2d(1, 3, 3, padding=1)
        with torch.no_grad():
            self.decoder[0].weight.copy_(first.weight[:, :LATENT_SIZE])
            self.decoder[0].bias.copy_(first.bias + first.weight[:, LATENT_SIZE + digit])
            self.style.weight.copy_(coefficients[:9].T.reshape(3, 1, 3, 3))
            self.style.bias.copy_(coefficients[9])

    def forward(self, latent):
        gray = self.decoder(latent).sigmoid().reshape(-1, 1, SIZE, SIZE)
        return self.style(gray).clamp(0, 1).permute(0, 2, 3, 1).contiguous()


def describe(rgb, judge, digit, style, nearest_source):
    answer = judge(rgb)
    digit_ok = answer[:, :DIGITS].argmax(1) == digit
    style_ok = answer[:, DIGITS:].argmax(1) == style
    pixels = rgb.flatten(1)
    neighbors = torch.cdist(pixels, nearest_source.flatten(1)).min(1).values / pixels.shape[1] ** .5
    return {"digit_accuracy": digit_ok.float().mean().item(),
            "style_accuracy": style_ok.float().mean().item(),
            "pair_accuracy": (digit_ok & style_ok).float().mean().item(),
            "pixel_spread": pixels.std(0, unbiased=False).square().mean().sqrt().item(),
            "nearest_source_rgb_rmse": neighbors.mean().item(),
            "near_duplicates": int((neighbors < .015).sum().item()),
            "samples": len(rgb)}


def bitmap_label(canvas, row, column, label):
    bits = {"0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711",
            "5": "74717", "6": "74757", "7": "71111", "8": "75757", "9": "75717",
            "A": "25755", "B": "65656", "C": "74447", "D": "65556", "E": "74647",
            "-": "00700", " ": "00000"}
    for index, char in enumerate(label):
        for y, value in enumerate(bits[char]):
            for x in range(3):
                if int(value) & (4 >> x):
                    top, left = row + 3 * y, column + 12 * index + 3 * x
                    canvas[top:top + 3, left:left + 3] = (238, 240, 245)


def save_contact_sheet(path, images):
    rows = 10
    cell, gap, scale, label_space = 40, 7, 5, 60
    block_width = label_space + images[0][2].shape[0] * (cell + gap)
    canvas = np.full((rows * (cell + gap) + 2 * gap, 2 * block_width + 3 * gap, 3),
                     (19, 23, 30), dtype=np.uint8)
    for index, (digit, style, samples) in enumerate(images):
        group, row = divmod(index, rows)
        y = gap + row * (cell + gap)
        x = gap + group * (block_width + gap)
        bitmap_label(canvas, y + 12, x + 6, f"{digit}-{chr(65 + style)}")
        for sample_index, sample in enumerate(samples):
            left = x + label_space + sample_index * (cell + gap)
            pixels = sample.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
            canvas[y:y + cell, left:left + cell] = pixels.mul(255).round().byte().numpy()
    write_png(path, canvas)


def run(seed, x, labels, output, reference_path, repeats, judge_kind):
    rng = torch.Generator().manual_seed(seed + 100)
    ids = split_data(labels, seed + 212)
    admitted = torch.ones(DIGITS, STYLES, dtype=torch.bool)
    digit_ids = torch.arange(DIGITS)
    admitted[digit_ids, (digit_ids + seed) % STYLES] = False
    admitted[digit_ids, (digit_ids + seed + 2) % STYLES] = False
    source_rgb, source_digits, source_styles, source_base = render_examples(
        x, labels, ids["source"], admitted, rng)
    assert bool(admitted[source_digits, source_styles].all())
    assert all(len(group) for group in ids.values())
    content, content_seconds = train_vae(x[ids["source"]], condition(labels[ids["source"]]), seed, 94)
    styles, style_seconds = train_styles(x[source_base], source_rgb, source_styles)
    joint, joint_seconds = train_vae(source_rgb.flatten(1), condition(source_digits, source_styles), seed + 1, 64)
    judge_rgb, judge_digits, judge_styles, _ = render_examples(x, labels, ids["judge"], admitted, rng)
    judge_functions = {"shared-rgb": fit_shared_rgb_judge, "factorized": fit_factorized_judge}
    judge = judge_functions[judge_kind](judge_rgb, judge_digits, judge_styles, seed + 6)
    pairs = (~admitted).nonzero().tolist()
    reference_rgb, reference_digits, reference_styles, _ = render_examples(
        x, labels, ids["reference"], ~admitted, rng, noise=0)
    rows, images, compile_seconds, trace_export_seconds = [], [], [], []
    max_reload_difference = 0.
    latent = torch.randn((repeats, LATENT_SIZE), generator=torch.Generator().manual_seed(seed + 919))
    export_all = seed == 41
    if export_all:
        reference_path.mkdir(exist_ok=True, parents=True)

    for digit, style in pairs:
        with torch.no_grad():
            start = perf_counter()
            assembled = FixedGenerator(content.decoder, digit, styles[style]).eval()
            compile_seconds.append(perf_counter() - start)
            assembled_rgb = assembled(latent).reshape(-1, SIZE * SIZE, 3)
            digit_vector = torch.full((repeats,), digit)
            style_vector = torch.full((repeats,), style)
            content_input = torch.cat((latent, condition(digit_vector)), dim=1)
            gray = content.decoder(content_input).sigmoid()
            joint_input = torch.cat((latent, condition(digit_vector, style_vector)), dim=1)
            target = (reference_digits == digit) & (reference_styles == style)
            nearest_base = x[ids["source"]][labels[ids["source"]] == digit]
            # For nearest-source only, compare with oracle-restyled training glyphs.
            nearest_image = procedural(nearest_base, torch.full((len(nearest_base),), style))
            predictions = {"assembled": assembled_rgb,
                           "hand_colorizer": procedural(gray, style_vector, use_echo=False),
                           "procedural_oracle": procedural(gray, style_vector),
                           "joint_vae": joint.decoder(joint_input).sigmoid().reshape(-1, SIZE * SIZE, 3),
                           "real_held_out": reference_rgb[target]}
            oracle = predictions["procedural_oracle"]
            for method, prediction in predictions.items():
                metrics = describe(prediction, judge, digit, style, nearest_image)
                metrics["oracle_style_rmse"] = ((prediction - oracle).square().mean().sqrt().item()
                                                if method in ("assembled", "hand_colorizer") else "")
                rows.append({"seed": seed, "digit": digit, "style": style, "method": method, **metrics})
            if export_all:
                start = perf_counter()
                model_path = reference_path / f"digit{digit}_style{chr(65 + style)}.pt"
                traced = torch.jit.freeze(torch.jit.trace(assembled, latent[:2]))
                torch.jit.save(traced, str(model_path))
                trace_export_seconds.append(perf_counter() - start)
                restored = torch.jit.load(str(model_path)).eval()
                actual = restored(latent)
                difference = (actual - assembled_rgb.reshape(-1, SIZE, SIZE, 3)).abs().max().item()
                max_reload_difference = max(max_reload_difference, difference)
                assert difference <= 1e-6
                images.append((digit, style, actual[:6]))

    if export_all:
        save_contact_sheet(output / "heldout_samples.png", images)
    audit = {"seed": seed, "judge": judge_kind, "torch": torch.__version__,
             "split_ids": {key: group.tolist() for key, group in ids.items()},
             "held_out_pairs": pairs, "seen_pairs": admitted.nonzero().tolist(),
             "source_color_examples": len(source_rgb), "judge_color_examples": len(judge_rgb),
             "reference_examples": len(reference_rgb), "trained_content_seconds": content_seconds,
             "trained_style_seconds": style_seconds, "trained_joint_seconds": joint_seconds,
             "compile_median_ms": 1000 * float(np.median(compile_seconds)),
             "export_median_ms": 1000 * float(np.median(trace_export_seconds)) if export_all else None,
             "reload_max_abs_difference": max_reload_difference if export_all else None}
    print(f"seed {seed}: learned content {content_seconds:.2f}s, learned style {style_seconds:.3f}s, "
          f"joint {joint_seconds:.2f}s, assembled pair accuracy "
          f"{np.mean([r['pair_accuracy'] for r in rows if r['method'] == 'assembled']):.3f}", flush=True)
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "vision" / "digits.csv.gz")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--judge", choices=("factorized", "shared-rgb"), default="factorized")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    x, labels = load_data(args.data)
    all_rows, audits = [], []
    for seed in args.seeds:
        rows, audit = run(seed, x, labels, output, output / "weights", args.samples, args.judge)
        all_rows.extend(rows)
        audits.append(audit)
    with (output / "per_pair.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    (output / "audit.json").write_text(json.dumps(audits, indent=2) + "\n", encoding="utf-8")
    summary = {}
    for method in sorted({row["method"] for row in all_rows}):
        method_rows = [row for row in all_rows if row["method"] == method]
        method_summary = {}
        for metric in ("digit_accuracy", "style_accuracy", "pair_accuracy", "pixel_spread",
                       "nearest_source_rgb_rmse", "oracle_style_rmse"):
            values = [row[metric] for row in method_rows if row[metric] != ""]
            if values:
                method_summary[metric] = {"mean": float(np.mean(values)), "minimum": float(np.min(values)),
                                          "maximum": float(np.max(values))}
        method_summary["total_near_duplicates"] = sum(row["near_duplicates"] for row in method_rows)
        method_summary["total_samples"] = sum(row["samples"] for row in method_rows)
        summary[method] = method_summary
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
