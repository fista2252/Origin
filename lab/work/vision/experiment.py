"""Strict zero-target visual composition. See README.md for the protocol."""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
DATA_SHA = '09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22'
COLORS = 5
DIGITS = 10
HIDDEN = 104
PALETTE = np.array([[.31, -.19, -.12], [-.22, .32, -.10], [-.12, -.20, .32],
                    [.16, .17, -.33], [.18, -.33, .15]], dtype=np.float32)
PAIRS = [(digit, color) for digit in range(DIGITS) for color in range(COLORS)]


def data():
    path = ROOT / 'digits.csv.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA
    values = np.loadtxt(path, delimiter=',', dtype=np.float32)
    assert values.shape == (1797, 65)
    return values[:, :64] / 16, values[:, 64].astype(np.int64)


def split_ids(labels, seed, confirm):
    lock_rng = np.random.default_rng(61931)
    split_rng = np.random.default_rng(seed)
    parts = {name: [] for name in ('source', 'validation', 'oracle', 'test')}
    for digit in range(DIGITS):
        indices = lock_rng.permutation(np.flatnonzero(labels == digit))
        lock_count = round(.22 * len(indices))
        locked = indices[:lock_count]
        pool = split_rng.permutation(indices[lock_count:])
        source_end = round(.68 * len(pool))
        val_end = source_end + round(.13 * len(pool))
        oracle_end = len(pool) if confirm else val_end + round(.10 * len(pool))
        parts['source'].extend(pool[:source_end])
        parts['validation'].extend(pool[source_end:val_end])
        parts['oracle'].extend(pool[val_end:oracle_end])
        parts['test'].extend(locked if confirm else pool[oracle_end:])
    assert sum(map(len, parts.values())) == len(set().union(*parts.values()))
    return {name: np.array(sorted(indices)) for name, indices in parts.items()}


def render(digits, labels, ids, admitted, seed, shift=False):
    original_ids = np.repeat(ids, COLORS)
    colors = np.tile(np.arange(COLORS), len(ids))
    keep = admitted[labels[original_ids], colors]
    original_ids, colors = original_ids[keep], colors[keep]
    originals = digits[original_ids, :, None]
    rng = np.random.default_rng(seed)
    count = len(original_ids)
    gain = rng.uniform(.58, 1.08, (count, 1, 1)) if not shift else rng.uniform(.40, .95, (count, 1, 1))
    background = rng.uniform(.01, .18, (count, 1, 1))
    tint = rng.normal(0, .035 if not shift else .08, (count, 1, 3))
    channel_gain = rng.normal(1, .06 if not shift else .18, (count, 1, 3))
    noise = rng.normal(0, .035 if not shift else .09, (count, 64, 3))
    foreground = gain * (.44 + PALETTE[colors, None, :])
    images = np.clip((background + originals * foreground) * channel_gain + tint + noise, 0, 1)
    return (torch.from_numpy(images.reshape(count, 192).astype(np.float32)),
            labels[original_ids], colors, original_ids)


class SourceModel(nn.Module):
    def __init__(self, attr):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(192, HIDDEN), nn.ReLU(),
                                      nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        self.readout = nn.Linear(HIDDEN, DIGITS + COLORS if attr else DIGITS * COLORS)

    def forward(self, x):
        return self.readout(self.features(x))


def fit_net(dataset, seed, kind, admitted=None):
    start = perf_counter()
    torch.manual_seed(seed)
    model = SourceModel(kind == 'attributes')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    x, digits, colors, _ = dataset
    digit_t, color_t = torch.from_numpy(digits), torch.from_numpy(colors)
    pair_t = digit_t * COLORS + color_t
    blocked = None if admitted is None else torch.from_numpy(~admitted.reshape(-1))
    for _ in range(40):
        for index in torch.randperm(len(x)).split(128):
            logits = model(x[index])
            if kind == 'attributes':
                loss = (F.cross_entropy(logits[:, :DIGITS], digit_t[index]) +
                        F.cross_entropy(logits[:, DIGITS:], color_t[index]))
            else:
                if blocked is not None:
                    logits = logits.masked_fill(blocked, -1e6)
                loss = F.cross_entropy(logits, pair_t[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval(), perf_counter() - start


def min_relu(inputs):
    while inputs.shape[1] > 1:
        paired = inputs.shape[1] // 2
        a = inputs[:, :paired]
        b = inputs[:, paired:2 * paired]
        reduced = a - torch.relu(a - b)
        if inputs.shape[1] % 2:
            reduced = torch.cat((reduced, inputs[:, -1:]), dim=1)
        inputs = reduced
    return inputs[:, 0]


class LinearSpline(nn.Module):
    """Two-endpoint clamped linear interpolation implemented with ReLU hinges."""

    def __init__(self, knots, values):
        super().__init__()
        slopes = values.diff() / knots.diff()
        self.register_buffer('knots', knots[:-1].float())
        self.register_buffer('maximum', knots[-1].float())
        self.register_buffer('slope_changes', slopes.diff(prepend=torch.zeros(1)).float())
        self.register_buffer('base', values[0].float())

    def forward(self, inputs):
        capped = inputs - torch.relu(inputs - self.maximum)
        hinges = torch.relu(capped.unsqueeze(-1) - self.knots)
        return self.base + (hinges * self.slope_changes).sum(dim=-1)


class PairDetector(nn.Module):
    """One RGB-to-score graph, with the requested attribute pair baked into its weights."""

    def __init__(self, source, digit, color, scales, mode):
        super().__init__()
        self.features = copy.deepcopy(source.features)
        self.differences = nn.Linear(HIDDEN, DIGITS + COLORS - 2)
        self.mode = mode
        if mode == 'spline':
            exp_knots = torch.linspace(-10, 5, 61, dtype=torch.float64)
            log_knots = torch.cat((torch.zeros(1), torch.logspace(-3, 3.2, 48, dtype=torch.float64)))
            self.exponential = LinearSpline(exp_knots, exp_knots.exp())
            self.logarithm = LinearSpline(log_knots, log_knots.log1p())
        desired = [digit] * (DIGITS - 1) + [DIGITS + color] * (COLORS - 1)
        rivals = [other for other in range(DIGITS) if other != digit]
        rivals += [DIGITS + other for other in range(COLORS) if other != color]
        scale = torch.cat((scales[0].expand(DIGITS - 1), scales[1].expand(COLORS - 1)))
        with torch.no_grad():
            self.differences.weight.copy_((source.readout.weight[desired] - source.readout.weight[rivals]) / scale[:, None])
            self.differences.bias.copy_((source.readout.bias[desired] - source.readout.bias[rivals]) / scale)

    def forward(self, images):
        differences = self.differences(self.features(images))
        if self.mode == 'product':
            zeros = torch.zeros_like(differences[:, :1])
            digits = torch.cat((zeros, -differences[:, :DIGITS - 1]), dim=1)
            colors = torch.cat((zeros, -differences[:, DIGITS - 1:]), dim=1)
            return digits.softmax(1)[:, 0] * colors.softmax(1)[:, 0]
        if self.mode == 'spline':
            terms = self.exponential(-differences)
            return -self.logarithm(terms[:, :DIGITS - 1].sum(1)) - self.logarithm(terms[:, DIGITS - 1:].sum(1))
        digit = min_relu(differences[:, :DIGITS - 1])
        color = min_relu(differences[:, DIGITS - 1:])
        minimum = digit - torch.relu(digit - color)
        if self.mode == 'violations':
            return torch.relu(minimum) - torch.relu(-differences).sum(dim=1)
        return minimum


class DecisionScore(nn.Module):
    def __init__(self, detector, threshold):
        super().__init__()
        self.detector = detector
        self.register_buffer('threshold', torch.tensor(threshold, dtype=torch.float32))

    def forward(self, images):
        return self.detector(images) - self.threshold


def attr_values(model, dataset):
    with torch.no_grad():
        x = dataset[0]
        logits = model(x)
        return logits[:, :DIGITS], logits[:, DIGITS:]


def margin(logits, index):
    rivals = [other for other in range(logits.shape[1]) if other != index]
    return logits[:, index] - logits[:, rivals].amax(1)


def additive_scores(attrs, pairs, scales):
    d, c = attrs
    digit_margins = np.column_stack([margin(d, digit).numpy() for digit, _ in pairs]) / float(scales[0])
    color_margins = np.column_stack([margin(c, color).numpy() for _, color in pairs]) / float(scales[1])
    probability = np.column_stack([(d.softmax(1)[:, digit] * c.softmax(1)[:, color]).numpy()
                                  for digit, color in pairs])
    return {'add': digit_margins + color_margins, 'probability_product': probability,
            'digit_only': digit_margins, 'color_only': color_margins}


def design(model, dataset):
    with torch.no_grad():
        features = model.features(dataset[0]).numpy().astype(np.float64)
    return np.column_stack((features, np.ones(len(features))))


def fit_pair_heads(features, dataset, pairs):
    _, digits, colors, _ = dataset
    regularizer = .08 * np.eye(features.shape[1])
    regularizer[-1, -1] = 0
    weights = []
    for digit, color in pairs:
        pos = (digit == digits) & (color == colors)
        same_digit = (digit == digits) & ~pos
        same_color = (color == colors) & ~pos
        obs_weights = .50 * pos / pos.sum() + .25 * same_digit / same_digit.sum() + .25 * same_color / same_color.sum()
        weighted = features.T * obs_weights
        weights.append(np.linalg.solve(weighted @ features + regularizer, weighted @ (2 * pos - 1)))
    return np.array(weights)


def task_kernel(pairs, train_pairs, signatures=None):
    query = np.array(pairs)
    train = np.array(train_pairs)
    distances = (query[:, None, :] != train[None, :, :]).sum(2)
    base = np.exp(-.8 * distances)
    if signatures is None:
        return base
    query_s = np.stack([signatures[pair] for pair in pairs])
    train_s = np.stack([signatures[pair] for pair in train_pairs])
    distances = ((query_s[:, None, :] - train_s[None, :, :]) ** 2).mean(2)
    return .20 * base + .80 * np.exp(-distances)


def predict_heads(seen, weights, requested, signatures=None, loo=False):
    kernel = task_kernel(seen, seen, signatures) + .08 * np.eye(len(seen))
    if loo:
        inverse = np.linalg.inv(kernel)
        return weights - (inverse @ weights) / np.diag(inverse)[:, None]
    return task_kernel(requested, seen, signatures) @ np.linalg.solve(kernel, weights)


def signatures(attrs):
    d, c = (values.numpy().T.astype(np.float64) for values in attrs)
    d = (d - d.mean(1, keepdims=True)) / d.std(1, keepdims=True).clip(.01)
    c = (c - c.mean(1, keepdims=True)) / c.std(1, keepdims=True).clip(.01)
    return {(digit, color): np.concatenate((d[digit], c[color])) for digit, color in PAIRS}


def groups(dataset, pair):
    _, digits, colors, _ = dataset
    right_digit = digits == pair[0]
    right_color = colors == pair[1]
    return [right_digit & right_color, right_digit & ~right_color, ~right_digit & right_color,
            ~right_digit & ~right_color]


def tuning(scores, dataset, pairs):
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 111)))
    errors = np.zeros(len(candidates))
    for index, pair in enumerate(pairs):
        pos, digit, color, _ = groups(dataset, pair)
        column = scores[:, index]
        errors += .5 * (column[pos, None] < candidates).mean(0)
        errors += .25 * (column[digit, None] >= candidates).mean(0)
        errors += .25 * (column[color, None] >= candidates).mean(0)
    return float(candidates[errors.argmin()])


def average_precision(scores, pos, weights):
    order = np.argsort(-scores, kind='stable')
    ordered_scores = scores[order]
    increment = (weights * pos)[order]
    cut = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), len(pos) - 1]
    hits = increment.cumsum()[cut]
    precision = hits / weights[order].cumsum()[cut].clip(1e-15)
    return float((np.diff(np.r_[0, hits]) * precision).sum() / hits[-1])


def metrics(scores, threshold, dataset, pair):
    positive, digit, color, easy = groups(dataset, pair)
    assert all(mask.any() for mask in (positive, digit, color, easy))
    predict = scores >= threshold
    fn = float((~predict[positive]).mean())
    digit_fp, color_fp, easy_fp = [float(predict[mask].mean()) for mask in (digit, color, easy)]
    hard_weights = .50 * positive / positive.sum() + .25 * digit / digit.sum() + .25 * color / color.sum()
    return dict(ber=.5 * fn + .25 * digit_fp + .25 * color_fp, fnr=fn, fpr_same_digit=digit_fp,
                fpr_same_color=color_fp, fpr_easy=easy_fp, ap_balanced=average_precision(scores, positive, hard_weights),
                ap_all=average_precision(scores, positive, np.ones(len(positive))),
                positive_count=int(positive.sum()), same_digit_count=int(digit.sum()),
                same_color_count=int(color.sum()), easy_count=int(easy.sum()))


def model_params(model):
    return sum(parameter.numel() for parameter in model.parameters())


def execute_bank(detectors, dataset):
    with torch.no_grad():
        return np.column_stack([detector(dataset[0]).numpy() for detector in detectors])


def run(seed, confirm, export_dir=None):
    t0 = perf_counter()
    x, labels = data()
    ids = split_ids(labels, seed, confirm)
    held = [(digit, (3 * digit + seed) % COLORS) for digit in range(DIGITS)]
    held_set = set(held)
    seen = [pair for pair in PAIRS if pair not in held_set]
    keep = np.ones((DIGITS, COLORS), dtype=bool)
    for digit, color in held:
        keep[digit, color] = False
    all_pairs = np.ones_like(keep)
    source = render(x, labels, ids['source'], keep, 100 * seed + 1)
    val = render(x, labels, ids['validation'], keep, 100 * seed + 2)
    render_time = perf_counter() - t0
    oracle_data = render(x, labels, ids['oracle'], all_pairs, 100 * seed + 3)
    test = render(x, labels, ids['test'], all_pairs, 100 * seed + 4)
    stress = render(x, labels, ids['test'], all_pairs, 100 * seed + 5, shift=True)
    for source_split in (source, val):
        assert not (set(zip(source_split[1], source_split[2])) & held_set)
        assert set(zip(source_split[1], source_split[2])) == set(seen)
    attrs, attr_s = fit_net(source, seed, 'attributes')
    target_source, target_s = fit_net(source, seed + 500, 'source pair labels', keep)
    oracle, oracle_s = fit_net(oracle_data, seed + 600, 'oracle')
    t0 = perf_counter()
    val_attrs = attr_values(attrs, val)
    scales = [logits.topk(2, dim=1).values.diff(dim=1).abs().median().clamp(min=.10) for logits in val_attrs]
    unit_scales = torch.ones(2)
    attr_validation_s = perf_counter() - t0
    t0 = perf_counter()
    spline_validation = [PairDetector(attrs, digit, color, unit_scales, 'spline').eval() for digit, color in seen]
    spline_threshold = tuning(execute_bank(spline_validation, val), val, seen)
    spline_validation_s = perf_counter() - t0
    del spline_validation
    t0 = perf_counter()
    source_target_features = design(target_source, source)
    source_attr_features = design(attrs, source)
    val_target_features = design(target_source, val)
    val_attr_features = design(attrs, val)
    target_pair_heads = fit_pair_heads(source_target_features, source, seen)
    attr_pair_heads = fit_pair_heads(source_attr_features, source, seen)
    task_signatures = signatures(val_attrs)
    fit_direct_ridge = fit_pair_heads(design(attrs, oracle_data), oracle_data, held)
    selector = additive_scores(val_attrs, seen, scales)
    selector['target_only_ridge'] = val_target_features @ predict_heads(seen, target_pair_heads, seen, loo=True).T
    selector['attribute_ridge'] = val_attr_features @ predict_heads(seen, attr_pair_heads, seen, task_signatures, loo=True).T
    thresholds = {name: tuning(score, val, seen) for name, score in selector.items() if name not in ('digit_only', 'color_only')}
    thresholds['compiled_spline'] = spline_threshold
    prep_s = perf_counter() - t0

    t0 = perf_counter()
    minimum = [PairDetector(attrs, digit, color, scales, 'min').eval() for digit, color in held]
    min_s = (perf_counter() - t0) / len(held)
    t0 = perf_counter()
    violations = [PairDetector(attrs, digit, color, scales, 'violations').eval() for digit, color in held]
    violations_s = (perf_counter() - t0) / len(held)
    t0 = perf_counter()
    product = [PairDetector(attrs, digit, color, unit_scales, 'product').eval() for digit, color in held]
    product_s = (perf_counter() - t0) / len(held)
    t0 = perf_counter()
    spline = [PairDetector(attrs, digit, color, unit_scales, 'spline').eval() for digit, color in held]
    spline_s = (perf_counter() - t0) / len(held)
    shuffled = [PairDetector(attrs, (digit + 3) % DIGITS, (color + 2) % COLORS, scales, 'min').eval()
                for digit, color in held]
    t0 = perf_counter()
    ridge_target = predict_heads(seen, target_pair_heads, held)
    ridge_attr = predict_heads(seen, attr_pair_heads, held, task_signatures)
    head_s = (perf_counter() - t0) / (2 * len(held))

    precision = {'max_score_diff': None, 'max_product_diff': None, 'exports': []}
    if export_dir:
        for name, competing, threshold in (
            ('min', minimum[0], 0), ('violations', violations[0], 0),
            ('product', product[0], thresholds['probability_product']), ('spline', spline[0], spline_threshold),
        ):
            t0 = perf_counter()
            example = torch.zeros((10, 192), dtype=torch.float32)
            network = DecisionScore(competing, threshold).eval()
            with torch.no_grad():
                # Shape branches depend on fixed layer widths. Batch size stays dynamic.
                traced = torch.jit.freeze(torch.jit.trace(network, example))
                digit, color = held[0]
                path = export_dir / f'{name}_seed{seed}_digit{digit}_color{color}.pt'
                traced.save(str(path))
                export_s = perf_counter() - t0
                loaded = torch.jit.load(str(path)).eval()
                images = test[0][:257]
                diff = float((loaded(images) - network(images)).abs().max())
            assert diff < 2e-5
            precision['exports'].append(dict(file=path.name, bytes=path.stat().st_size, export_s=export_s,
                                             reload_max_abs=diff, pair=held[0]))

    rows = []
    for test_name, dataset in (('standard', test), ('stress', stress)):
        logits = attr_values(attrs, dataset)
        scores = additive_scores(logits, held, scales)
        scores['add_untuned'] = scores['add']
        with torch.no_grad():
            for name, detectors in (('compiled_min', minimum), ('compiled_violations', violations),
                                    ('compiled_spline', spline), ('shuffled', shuffled)):
                scores[name] = execute_bank(detectors, dataset)
            product_error = float(np.max(np.abs(execute_bank(product, dataset) - scores['probability_product'])))
            assert product_error < 2e-5
            expected = np.column_stack([(logits[0].argmax(1).numpy() == digit) &
                                        (logits[1].argmax(1).numpy() == color) for digit, color in held])
            analytic = np.minimum(scores['digit_only'], scores['color_only'])
            score_error = float(np.max(np.abs(scores['compiled_min'] - analytic)))
            assert score_error < 2e-5
            for name in ('compiled_min', 'compiled_violations'):
                assert np.array_equal(scores[name] >= 0, expected)
            direct = oracle(dataset[0]).numpy().reshape(len(dataset[0]), DIGITS * COLORS)
            scores['direct_supervised'] = np.column_stack([margin(torch.from_numpy(direct), digit * COLORS + color).numpy()
                                                            for digit, color in held])
        test_target = design(target_source, dataset)
        test_attr = design(attrs, dataset)
        scores['target_only_ridge'] = test_target @ ridge_target.T
        scores['attribute_ridge'] = test_attr @ ridge_attr.T
        scores['direct_supervised_ridge'] = test_attr @ fit_direct_ridge.T
        for method, matrix in scores.items():
            threshold = thresholds.get(method, 0)
            for index, (digit, color) in enumerate(held):
                rows.append(dict(seed=seed, test=test_name, method=method, digit=digit, color=color,
                                 threshold=threshold, **metrics(matrix[:, index], threshold, dataset, (digit, color))))
        precision['max_score_diff'] = max(precision['max_score_diff'] or 0, score_error)
        precision['max_product_diff'] = max(precision['max_product_diff'] or 0, product_error)

    attr_winners = {test_name: [float((logits.argmax(1).numpy() == target).mean())
                              for logits, target in zip(attr_values(attrs, dataset), dataset[1:3])]
                    for test_name, dataset in (('standard', test), ('stress', stress))}
    timing = dict(seed=seed, source_render_s=render_time, attribute_train_s=attr_s, target_source_train_s=target_s,
                  oracle_train_s=oracle_s, source_baselines_and_calibration_s=prep_s, min_construction_s=min_s,
                  attribute_validation_s=attr_validation_s, spline_validation_s=spline_validation_s,
                  violations_construction_s=violations_s, product_construction_s=product_s,
                  spline_construction_s=spline_s, ridge_construction_avg_s=head_s)
    audit = dict(seed=seed, held=held, id_lists={name: index.tolist() for name, index in ids.items()},
                 rendered_counts={key: len(split[0]) for key, split in zip(ids, (source, val, oracle_data, test))},
                 forbidden_source_pairs=0, forbidden_validation_pairs=0, scales=[float(v) for v in scales],
                 attr_accuracy=attr_winners, attr_model_params=model_params(attrs),
                 detector_params=model_params(minimum[0]), direct_model_params=model_params(oracle),
                 spline_fixed_coefficients=sum(buffer.numel() for buffer in spline[0].buffers()),
                 precision=precision)
    return rows, timing, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    results, times, audits = [], [], []
    for index, seed in enumerate(args.seeds):
        rows, timing, audit = run(seed, args.confirm, ROOT if args.confirm and index == 0 else None)
        results.extend(rows)
        times.append(timing)
        audits.append(audit)
        selected = [row for row in rows if row['test'] == 'standard']
        summary = {method: round(float(np.mean([r['ber'] for r in selected if r['method'] == method])), 4)
                   for method in sorted({row['method'] for row in selected})}
        print(f'{seed} {summary}', flush=True)
        with (ROOT / f'{args.name}_per_pair.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(results)
        payload = dict(confirm=args.confirm, data_sha256=DATA_SHA, torch=torch.__version__, numpy=np.__version__,
                       torch_threads=torch.get_num_threads(), timing=times, audit=audits)
        (ROOT / f'{args.name}_audit.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
