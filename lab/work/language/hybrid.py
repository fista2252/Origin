"""Run the preselected new-book test and export standalone hybrid artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment import (
    CONTEXT, MODEL_SPEC, SOURCE, VOCAB, adaptation, book, examples, generated_model,
    head_statistics, load_model, lookup, ngram_counts, ngram_keys, normalize,
    query_slice, support_slice,
)

FRESH = {"austen": (158, 161), "carroll": (11, 620), "shelley": (84, 64555)}
DAMPING = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
NEURAL_FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
NGRAM_SOURCE_SCALES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def merge_ngrams(source, support, source_scale):
    tables = []
    for source_group, support_group in zip(source, support):
        group = []
        for source_table, support_table in zip(source_group, support_group):
            keys = np.union1d(source_table[0], support_table[0])
            counts = source_scale * lookup(source_table, keys) + lookup(support_table, keys)
            group.append((keys, counts))
        tables.append(group)
    return tables


def ngram_probability(width, outcomes, tables):
    prediction = np.full(len(outcomes), 1 / VOCAB)
    for depth, (context_counts, outcome_counts) in enumerate(tables):
        denominator = lookup(context_counts, width[depth]) + 4
        numerator = lookup(outcome_counts, width[depth] * VOCAB + outcomes)
        prediction = (numerator + 4 * prediction) / denominator
    return prediction


@torch.inference_mode()
def neural_probability(model, rows):
    parts = [
        model(batch[:, :-1]).softmax(1).gather(1, batch[:, -1:]).flatten().cpu().numpy()
        for batch in rows.split(1024)
    ]
    return np.concatenate(parts).astype(np.float64)


def bpc(probability):
    return float(-np.log2(probability).mean())


def mixture(ngram, neural, neural_fraction):
    return (1 - neural_fraction) * ngram + neural_fraction * neural


def weight_selection(ngram, model, validation):
    neural = neural_probability(model, validation)
    return min(NEURAL_FRACTIONS, key=lambda weight: bpc(mixture(ngram, neural, weight)))


def lookup_bytes(ngrams):
    return sum(keys.nbytes + counts.nbytes for group in ngrams for keys, counts in group)


def save_hybrid(path, model, ngrams, weight):
    arrays = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}
    for order, group in enumerate(ngrams):
        for index, (keys, counts) in enumerate(group):
            arrays[f"ngram_{order}_{index}_keys"] = keys
            arrays[f"ngram_{order}_{index}_counts"] = counts
    np.savez_compressed(path, spec=json.dumps(MODEL_SPEC), neural_fraction=weight, order=len(ngrams), **arrays)


def load_hybrid(path, device):
    model = load_model(path, device)
    with np.load(path, allow_pickle=False) as artifact:
        tables = [
            [
                (artifact[f"ngram_{order}_{index}_keys"], artifact[f"ngram_{order}_{index}_counts"])
                for index in range(2)
            ]
            for order in range(artifact["order"].item())
        ]
        return model, tables, artifact["neural_fraction"].item()


@torch.inference_mode()
def prediction(model, tables, weight, prompt):
    context = normalize(prompt).rjust(CONTEXT)[-CONTEXT:]
    encoded = [ord(character) - 32 for character in context]
    width = [0]
    for depth in range(1, len(tables)):
        width.append(width[-1] + VOCAB ** (depth - 1) * encoded[-depth])
    outcomes = np.arange(VOCAB)
    ngram = ngram_probability(width, outcomes, tables)
    rows = torch.tensor([encoded])
    neural = model(rows).softmax(1)[0].numpy()
    probabilities = mixture(ngram, neural, weight)
    np.testing.assert_allclose(probabilities.sum(), 1.0, atol=1e-7, rtol=1e-7)
    return {chr(index + 32): probabilities[index] for index in np.argsort(-probabilities)[:5]}


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    source = load_model(args.source, device)
    source_metadata = json.loads(args.source.with_suffix(".json").read_text(encoding="utf-8"))
    args.result.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)
    source_tokens = [book(book_id, args.data)[0] for book_id in SOURCE]
    start = time.perf_counter()
    source_ngrams = ngram_counts(source_tokens)
    result = {
        "source_model": source_metadata,
        "source_parameters": sum(parameter.numel() for parameter in source.parameters()),
        "source_artifact_bytes": args.source.stat().st_size,
        "source_ngram_setup_seconds": time.perf_counter() - start,
        "device": str(device),
        "tasks": {},
    }
    for name, (support_id, query_id) in FRESH.items():
        support_tokens, support_meta = book(support_id, args.data)
        support_tokens, support_start = support_slice(support_tokens)
        support = examples(support_tokens, device)
        boundary = len(support) * 3 // 4
        prefix = support_tokens[:boundary]
        suffix = support_tokens[boundary:]
        validation = support[boundary:]
        train = support[:boundary - CONTEXT]

        start = time.perf_counter()
        prefix_ngrams = ngram_counts([prefix])
        validation_width, validation_outcome = ngram_keys(suffix, 4)
        candidates = {}
        for source_scale in NGRAM_SOURCE_SCALES:
            tables = merge_ngrams(source_ngrams, prefix_ngrams, source_scale)
            candidates[source_scale] = ngram_probability(validation_width, validation_outcome, tables)
        selected_scale = min(candidates, key=lambda scale: bpc(candidates[scale]))
        selected_ngrams = candidates[selected_scale]
        ngram_selection_seconds = time.perf_counter() - start
        start = time.perf_counter()
        ngram = merge_ngrams(source_ngrams, ngram_counts([support_tokens]), selected_scale)
        ngram_refit_seconds = time.perf_counter() - start

        adapted, generated_record = adaptation(source, support, "generated", 0, DAMPING)
        start = time.perf_counter()
        partial = generated_model(source, head_statistics(source, train), generated_record["damping"])
        adapted_fraction = weight_selection(selected_ngrams, partial, validation)
        untouched_fraction = weight_selection(selected_ngrams, source, validation)
        hybrid_selection_seconds = time.perf_counter() - start
        path = args.result / f"{name}_hybrid.npz"
        start = time.perf_counter()
        save_hybrid(path, adapted, ngram, adapted_fraction)
        artifact_write_seconds = time.perf_counter() - start
        cpu_model, cpu_tables, cpu_weight = load_hybrid(path, "cpu")
        prediction(cpu_model, cpu_tables, cpu_weight, "It was a very")
        reloaded, compiled_ngram, weight = load_hybrid(path, device)
        assert weight == adapted_fraction
        with torch.inference_mode():
            torch.testing.assert_close(reloaded(support[:128, :-1]), adapted(support[:128, :-1]), rtol=0, atol=0)

        # Read and score the untouched query book only after all settings are fixed.
        query_tokens, query_meta = book(query_id, args.data)
        query_tokens, query_start = query_slice(query_tokens)
        query = examples(query_tokens, device)
        query_width, query_outcome = ngram_keys(query_tokens, 4)
        start = time.perf_counter()
        ngram_predictions = ngram_probability(query_width, query_outcome, compiled_ngram)
        ngram_query_seconds = time.perf_counter() - start
        np.testing.assert_array_equal(ngram_predictions, ngram_probability(query_width, query_outcome, ngram))
        start = time.perf_counter()
        adapted_predictions = neural_probability(reloaded, query)
        neural_query_seconds = time.perf_counter() - start
        untouched_predictions = neural_probability(source, query)
        ngram_source_predictions = ngram_probability(query_width, query_outcome, source_ngrams)
        result["tasks"][name] = {
            "support_book": {"id": support_id, "offset": support_start, **support_meta},
            "query_book": {"id": query_id, "offset": query_start, **query_meta},
            "support_characters": len(support),
            "query_characters": len(query),
            "source_bpc": bpc(untouched_predictions),
            "source_ngram_bpc": bpc(ngram_source_predictions),
            "adapted_ngram_bpc": bpc(ngram_predictions),
            "generated_bpc": bpc(adapted_predictions),
            "untouched_hybrid_bpc": bpc(mixture(ngram_predictions, untouched_predictions, untouched_fraction)),
            "generated_hybrid_bpc": bpc(mixture(ngram_predictions, adapted_predictions, adapted_fraction)),
            "damping": generated_record["damping"],
            "ngram_source_scale": selected_scale,
            "untouched_neural_fraction": untouched_fraction,
            "generated_neural_fraction": adapted_fraction,
            "ngram_selection_seconds": ngram_selection_seconds,
            "ngram_refit_seconds": ngram_refit_seconds,
            "generated_selection_seconds": generated_record["selection_seconds"],
            "generated_refit_seconds": generated_record["refit_seconds"],
            "hybrid_selection_seconds": hybrid_selection_seconds,
            "hybrid_artifact_write_seconds": artifact_write_seconds,
            "ngram_query_seconds": ngram_query_seconds,
            "neural_query_seconds": neural_query_seconds,
            "ngram_array_bytes": lookup_bytes(ngram),
            "hybrid_artifact_bytes": path.stat().st_size,
            "verified_exact_roundtrip": True,
        }
        print(name, {field: round(value, 4) for field, value in result["tasks"][name].items() if field.endswith("_bpc")}, flush=True)
        (args.result / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory / "data")
    parser.add_argument("--result", type=Path, default=directory / "fresh")
    parser.add_argument("--source", type=Path, default=directory / "results" / "source.npz")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--prompt", default="It was a very")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.predict:
        print(json.dumps(prediction(*load_hybrid(args.predict, "cpu"), args.prompt)))
    else:
        run(args)


if __name__ == "__main__":
    main()
