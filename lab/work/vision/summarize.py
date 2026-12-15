"""Aggregate confirmation results and independently check standalone deployment."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch


ROOT = Path(__file__).resolve().parent
METRICS = ('ber', 'ap_balanced', 'ap_all', 'fnr', 'fpr_same_digit', 'fpr_same_color', 'fpr_easy')


def deployment(audit):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    observations = []
    images = torch.rand((256, 192), generator=torch.Generator().manual_seed(81))
    for info in audit[0]['precision']['exports']:
        start = perf_counter()
        net = torch.jit.load(str(ROOT / info['file'])).eval()
        load_ms = (perf_counter() - start) * 1e3
        graph = str(net.inlined_graph)
        softmax_used = 'aten::softmax' in graph
        assert softmax_used == info['file'].startswith('product')
        assert 'aten::exp(' not in graph and 'aten::log' not in graph
        latencies = {}
        with torch.inference_mode():
            for count in (1, 256):
                batch = images[:count]
                for _ in range(10):
                    output = net(batch)
                assert output.shape == (count,) and output.isfinite().all()
                times = []
                for _ in range(50):
                    start = perf_counter()
                    net(batch)
                    times.append((perf_counter() - start) * 1e3)
                latencies[str(count)] = statistics.median(times)
        observations.append({**info, 'fresh_process_load_ms': load_ms, 'forward_median_ms': latencies,
                             'has_softmax': softmax_used})
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    with (ROOT / f'{args.name}_per_pair.csv').open(newline='') as source:
        cells = list(csv.DictReader(source))
    raw = json.loads((ROOT / f'{args.name}_audit.json').read_text(encoding='utf-8'))
    by_pop = defaultdict(list)
    for row in cells:
        by_pop[row['test'], row['method'], int(row['seed'])].append(row)
    population = []
    for (test, method, seed), rows in sorted(by_pop.items()):
        assert len(rows) == 10
        population.append(dict(test=test, method=method, seed=seed, **{
            key: statistics.mean(float(row[key]) for row in rows) for key in METRICS
        }))
    with (ROOT / f'{args.name}_per_population.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=population[0].keys())
        writer.writeheader()
        writer.writerows(population)
    aggregate = defaultdict(dict)
    for test, method in {(row['test'], row['method']) for row in population}:
        rows = [row for row in population if row['test'] == test and row['method'] == method]
        aggregate[test][method] = {key: statistics.mean(row[key] for row in rows) for key in METRICS}
    timing = {key: statistics.median(row[key] for row in raw['timing']) for key in raw['timing'][0] if key != 'seed'}
    attr_accuracy = {test: [statistics.mean(row['attr_accuracy'][test][index] for row in raw['audit'])
                            for index in (0, 1)] for test in ('standard', 'stress')}
    protocol = {key: [row[key] for row in raw['audit']] for key in ('rendered_counts', 'forbidden_source_pairs',
                                                                    'forbidden_validation_pairs')}
    outputs = dict(timing_median_seconds=timing, aggregate=aggregate, attribute_accuracy=attr_accuracy,
                   protocol=protocol, exports=deployment(raw['audit']) if raw['confirm'] else [])
    (ROOT / f'{args.name}_summary.json').write_text(json.dumps(outputs, indent=2), encoding='utf-8')
    for test, methods in sorted(aggregate.items()):
        print(test)
        for method, result in sorted(methods.items(), key=lambda row: row[1]['ber']):
            print(f"  {method:25s} BER {result['ber']:.4f}   AP {result['ap_balanced']:.4f}   AP all {result['ap_all']:.4f}")
    print(json.dumps({key: value for key, value in outputs.items() if key != 'aggregate'}, indent=2))


if __name__ == '__main__':
    main()
