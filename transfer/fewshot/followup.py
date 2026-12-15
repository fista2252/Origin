"""Run fixed, exploratory reconstruction and covariance comparisons on the same split."""

import argparse
import copy
import csv
import json
from pathlib import Path
from time import perf_counter

from benchmark import ROOT, inputs, source_affine
from generate import Features, generate, generate_lda, load_donor, save_model, support_views
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EPOCHS = 100
TRAIN_SEED = 4409


def train_reconstruction(initial, pixels, validation_pixels, device):
    torch.manual_seed(TRAIN_SEED)
    encoder = copy.deepcopy(initial).to(device).train()
    decoder = nn.Sequential(nn.Linear(Features.size, 192), nn.SiLU(), nn.Linear(192, 64)).to(device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], lr=.004, weight_decay=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0003)
    pixels = pixels.to(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for _ in range(EPOCHS):
        for index in torch.randperm(len(pixels), device=device).split(100):
            clean = pixels[index]
            shifted = source_affine(clean)
            views = torch.cat((clean, shifted))
            mask = (torch.rand_like(views) > .10).to(views.dtype)
            noisy = (views * mask + .56 * torch.randn_like(views)).clamp(0, 16)
            original, affine = encoder(noisy).chunk(2)
            reconstruction = decoder(torch.cat((original, affine))).sigmoid()
            loss = F.mse_loss(reconstruction, clean.repeat(2, 1) / 16)
            loss += .05 * (original - affine).square().sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    duration = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    encoder, decoder = encoder.eval().cpu(), decoder.eval().cpu()
    with torch.inference_mode():
        validation_mse = F.mse_loss(decoder(encoder(validation_pixels)).sigmoid(), validation_pixels / 16).item()
    return encoder, {'fit_s': duration, 'epochs': EPOCHS, 'seed': TRAIN_SEED, 'torch': str(torch.__version__),
                     'source_holdout_clean_pixel_mse': validation_mse, 'peak_cuda_allocated_bytes': peak,
                     'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}


class Pixels(nn.Module):
    size = 64

    def forward(self, pixels):
        return pixels / 16


@torch.inference_mode()
def evaluate(pixels, labels, train, blind, support, learned, random, reconstruct, output):
    raw = Pixels().eval()
    encoders = {'raw': raw, 'learned_cnn': learned, 'random_cnn': random, 'reconstruct_cnn': reconstruct}
    priors = {}
    prior_build_ms = {}
    variants = [('reconstruct_cnn', 'ridge', 'reconstruct_cnn')]
    for name, encoder in encoders.items():
        start = perf_counter()
        bank = encoder(pixels[train])
        priors[name, 'opus_lda'] = bank.numpy()
        affine_bank = encoder(support_views(pixels[train])).reshape(-1, len(train), encoder.size)
        priors[name, 'affine_lda'] = (affine_bank[3:] - bank).flatten(end_dim=1).numpy()
        priors[name, 'support_lda'] = np.zeros((1, encoder.size))
        prior_build_ms[name] = (perf_counter() - start) * 1000
        variants.extend((name, head, f'{name}_{head}') for head in ('opus_lda', 'affine_lda', 'support_lda'))
    bank_path = output / 'reconstruct_opus_prior.npy'
    np.save(bank_path, priors['reconstruct_cnn', 'opus_lda'], allow_pickle=False)
    export_names = {'reconstruct_cnn': 'digits5to9_reconstruct.pt',
                    'reconstruct_cnn_opus_lda': 'digits5to9_reconstruct_opus.pt'}
    classifiers = []
    exports = {}
    for seed, draws in support.items():
        for shots, indices in draws.items():
            for name, head, method in variants:
                start = perf_counter()
                if head == 'ridge':
                    model = generate(reconstruct, pixels[indices], labels[indices])
                else:
                    model = generate_lda(encoders[name], pixels[indices], labels[indices], priors[name, head])
                build_ms = (perf_counter() - start) * 1000
                if method in export_names and seed == 1931 and shots == 5:
                    export_path = output / export_names[method]
                    save_model(model, export_path)
                    exports[method] = {'file': export_path.name, 'size_bytes': export_path.stat().st_size}
                classifiers.append((seed, shots, method, model, build_ms))
    rows, tasks = [], []
    query = pixels[blind]
    target = labels[blind].numpy()
    for seed, shots, method, model, build_ms in classifiers:
        start = perf_counter()
        scores = model(query).numpy()
        query_ms = (perf_counter() - start) * 1000
        assert scores.shape == (len(blind), 5) and np.isfinite(scores).all()
        prediction = scores.argmax(1) + 5
        if method in exports and seed == 1931 and shots == 5:
            loaded = torch.jit.load(str(output / exports[method]['file']), map_location='cpu')
            reloaded = loaded(query).numpy()
            np.testing.assert_allclose(reloaded, scores, atol=1e-6, rtol=1e-5)
            exports[method]['reload_max_abs_error'] = float(np.max(np.abs(reloaded - scores)))
        tasks.append({'seed': seed, 'shots': shots, 'method': method,
                      'accuracy': float((prediction == target).mean()), 'build_ms': build_ms, 'query_ms': query_ms})
        rows.extend((seed, shots, method, int(row_id), int(label), int(pred), *logits)
                    for row_id, label, pred, logits in zip(blind, target, prediction, scores))
    exports['reconstruct_cnn_opus_lda']['prior'] = bank_path.name
    return tasks, rows, exports, prior_build_ms


def summarize(tasks, original):
    samples = {}
    for task in original + tasks:
        samples.setdefault((task['shots'], task['method']), {})[task['seed']] = task
    draws = np.random.default_rng(81041).integers(0, 13, size=(10000, 13))
    result = {}
    for shots, method in samples:
        rows = sorted(samples[shots, method].values(), key=lambda row: row['seed'])
        accuracies = np.asarray([row['accuracy'] for row in rows])
        stats = {'mean_accuracy': float(accuracies.mean()), 'sd_across_support_draws': float(accuracies.std(ddof=1)),
                 'median_build_ms': float(np.median([row['build_ms'] for row in rows])),
                 'median_inference_421_ms': float(np.median([row['query_ms'] for row in rows]))}
        controls = ('learned_cnn', 'random_cnn', 'raw_rbf', 'augmented_raw_rbf')
        if method.endswith(('_opus_lda', '_affine_lda')):
            controls += (method.rsplit('_', 2)[0] + '_support_lda',)
        if method.startswith('reconstruct_cnn_'):
            controls += (method.replace('reconstruct_cnn_', 'random_cnn_', 1),)
        for control in controls:
            control_rows = samples[shots, control]
            differences = accuracies - np.asarray([control_rows[row['seed']]['accuracy'] for row in rows])
            stats[f'versus_{control}'] = {
                'mean_difference': float(differences.mean()),
                'paired_support_draw_bootstrap_ci95': np.quantile(differences[draws].mean(1), [.025, .975]).tolist(),
                'wins_ties_losses': [int((differences > 0).sum()), int((differences == 0).sum()), int((differences < 0).sum())],
            }
        result.setdefault(shots, {})[method] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT.parent / 'vision' / 'digits.csv.gz')
    parser.add_argument('--splits', type=Path, default=ROOT.parent / 'forge' / 'benchmarks' / 'splits.json')
    parser.add_argument('--reference', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pixels, labels, train, source_test, blind, support = inputs(args.data, args.splits)
    reference = json.loads((args.reference / 'metrics.json').read_text(encoding='utf-8'))
    assert train.tolist() == reference['protocol']['donor_ids']
    assert blind.tolist() == reference['protocol']['target_test_ids']
    for seed, draws in support.items():
        for shots, indices in draws.items():
            assert indices.tolist() == reference['protocol']['support_ids'][str(seed)][str(shots)]
    learned = load_donor(args.reference / 'donor.pt')
    random = load_donor(args.reference / 'donor_random.pt')
    reconstruct, training = train_reconstruction(random, pixels[train], pixels[source_test], torch.device(args.device))
    print('Source reconstruction', training, flush=True)
    torch.save(reconstruct.state_dict(), args.output_dir / 'donor_reconstruct.pt')
    reconstruct = load_donor(args.output_dir / 'donor_reconstruct.pt')
    tasks, scores, exports, prior_build_ms = evaluate(pixels, labels, train, blind, support, learned,
                                                       random, reconstruct, args.output_dir)
    summary = summarize(tasks, reference['tasks'])
    for shots, methods in summary.items():
        print(shots, {name: round(stats['mean_accuracy'] * 100, 2) for name, stats in methods.items()}, flush=True)
    metrics = {'classification': 'exploratory re-use of previously scored target query IDs',
               'protocol': reference['protocol'], 'source_reconstruction': training, 'exports': exports,
               'prior_build_ms': prior_build_ms, 'summary': summary, 'tasks': tasks}
    (args.output_dir / 'followup_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    with (args.output_dir / 'followup_scores.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['seed', 'shots', 'method', 'row_id', 'target', 'prediction',
                         *[f'score_{label}' for label in range(5, 10)]])
        writer.writerows(scores)


if __name__ == '__main__':
    main()
