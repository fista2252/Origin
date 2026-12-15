"""Build portable neural networks from numeric CSV files."""

import argparse
import base64
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import tempfile

import numpy as np

from runtime import (
    FORMAT_VERSION,
    Model,
    add_prediction_arguments,
    load_model,
    numeric_columns,
    predict_csv,
    read_csv,
)


def classification_targets(columns, rows, target, source):
    position = columns.index(target)
    labels = []
    for line, row in rows:
        label = row[position].strip()
        if not label:
            raise ValueError(f"{source}:{line}: class label cannot be empty")
        labels.append(label)
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("classification requires at least two distinct target values")
    try:
        parsed = {label: Decimal(label) for label in classes}
        if all(value.is_finite() for value in parsed.values()):
            classes.sort(key=lambda label: (parsed[label], label))
    except InvalidOperation:
        pass
    indices = {label: index for index, label in enumerate(classes)}
    one_hot = np.zeros((len(labels), len(classes)), dtype=np.float64)
    one_hot[np.arange(len(labels)), [indices[label] for label in labels]] = 1
    return one_hot, classes


def donor_order(donor, input_columns):
    if set(donor.input_columns) != set(input_columns):
        missing = sorted(set(input_columns) - set(donor.input_columns))
        extra = sorted(set(donor.input_columns) - set(input_columns))
        raise ValueError(f"donor feature names must match training features (missing={missing}, extra={extra})")
    return [input_columns.index(name) for name in donor.input_columns]


def import_donor(graph, weights, donor, old_to_new, layer_choice):
    node_offset = len(graph)
    for node in donor.spec["networks"]:
        prefix = f"n{len(graph)}_"
        layers = []
        for index, (old_weight, old_bias) in enumerate(node["layers"]):
            weight, bias = f"{prefix}W{index}", f"{prefix}b{index}"
            weights[weight], weights[bias] = donor.weights[old_weight], donor.weights[old_bias]
            layers.append([weight, bias])
        graph.append({
            "raw": [old_to_new[j] for j in node["raw"]],
            "features": [[index + node_offset, layer] for index, layer in node["features"]],
            "layers": layers,
        })
    layer_count = len(graph[-1]["layers"])
    layer_index = layer_count - 1 if layer_choice == "output" else max(0, layer_count - 2)
    return [len(graph) - 1, layer_index], layer_index


def fit_origin(raw, targets, args, input_columns):
    from engine import fit

    graph, weights, donor_features = [], {}, []
    for path in args.donor:
        donor = load_model(path)
        order = donor_order(donor, input_columns)
        reference, layer = import_donor(graph, weights, donor, order, args.donor_layer)
        values = donor.activations(raw[:, order])[-1][layer]
        donor_features.append((reference, values))

    available = 256 - raw.shape[1]
    widths = [values.shape[1] for _, values in donor_features]
    if sum(widths) > available and widths:
        if available < len(widths):
            raise ValueError("the origin engine needs at least one slot per donor within its 256-input limit")
        limits = [min(width, raw.shape[0] - 1, 255) for width in widths]
        widths = [0] * len(widths)
        while available > 0:
            active = [i for i, limit in enumerate(limits) if widths[i] < limit][:available]
            if not active:
                break
            for index in active:
                widths[index] += 1
            available -= len(active)

    parts, references, donor_info = [raw], [], []
    for (reference, values), width in zip(donor_features, widths):
        source_reference = reference
        original_width = values.shape[1]
        if width < original_width:
            sample_rows = np.linspace(0, len(values) - 1, min(256, len(values)), dtype=int)
            sample = values[sample_rows]
            mean = sample.mean(axis=0)
            _, _, axes = np.linalg.svd(sample - mean, full_matrices=False)
            projection = axes[:width].T.copy()
            bias = -mean @ projection
            add_head(graph, weights, {"W0": projection, "b0": bias}, [], [reference])
            reference = [len(graph) - 1, 0]
            values = values @ projection + bias
        parts.append(values)
        references.append(reference)
        donor_info.append({
            "network": source_reference[0], "layer": source_reference[1],
            "source_width": original_width, "width": width,
        })

    inputs = raw if len(parts) == 1 else np.concatenate(parts, axis=1)
    trained, info = fit(inputs, targets, kind=args.task, seed=args.seed)
    add_head(graph, weights, trained, input_columns, references)
    return graph, weights, donor_info, info


def fit_opus(raw, targets, args, input_columns):
    graph, weights, donor_info = [], {}, []
    if args.donor:
        from opus_router import fit_transfer

        if args.donor_layer != "hidden":
            raise ValueError("the Opus router reuses hidden units; use --donor-layer hidden")
        donors = []
        for path in args.donor:
            model = load_model(path)
            donor_order(model, input_columns)
            nodes = model.spec["networks"]
            if len(nodes) != 1 or len(nodes[0]["layers"]) != 2:
                raise ValueError(f"{path}: the Opus router requires a model with one hidden layer")
            node = nodes[0]
            donor_ordered = [model.input_columns[index] for index in node["raw"]]
            order = [donor_ordered.index(name) for name in input_columns]
            weight, bias = node["layers"][0]
            donors.append({"W0": model.weights[weight][order, :], "b0": model.weights[bias]})
            donor_info.append({"hidden_units": model.weights[weight].shape[1]})
        trained, info = fit_transfer(raw, targets, donors, kind=args.task, seed=args.seed)
    else:
        from opus_engine import fit

        trained, info = fit(raw, targets, kind=args.task, seed=args.seed)

    add_head(graph, weights, trained, input_columns, [])
    return graph, weights, donor_info, info


def add_head(graph, weights, trained, raw_columns, features):
    layers = []
    prefix = f"n{len(graph)}_" if graph else ""
    for layer in range(len(trained) // 2):
        weight, bias = f"{prefix}W{layer}", f"{prefix}b{layer}"
        weights[weight], weights[bias] = trained[f"W{layer}"], trained[f"b{layer}"]
        layers.append([weight, bias])
    graph.append({"raw": list(range(len(raw_columns))), "features": features, "layers": layers})


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot encode {type(value).__name__} in model.json")


def export_model(destination, spec, weights):
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"model output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    spec_json = json.dumps(spec, indent=2, ensure_ascii=False, default=json_value, allow_nan=False)
    runtime = Path(__file__).with_name("runtime.py").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".origin-") as temporary:
        staging = Path(temporary) / "model"
        staging.mkdir()
        archive = staging / "weights.npz"
        np.savez_compressed(archive, **weights)
        (staging / "model.json").write_text(spec_json + "\n", encoding="utf-8")
        payload = base64.b64encode(archive.read_bytes()).decode("ascii")
        chunks = "\n".join(f"    {payload[i:i + 100]!r}" for i in range(0, len(payload), 100))
        embedded = (
            "\n\n# Embedded model manifest and weights.\n"
            "import base64\n\n"
            f"_SPEC = {spec_json!r}\n"
            f"_ARCHIVE = (\n{chunks}\n)\n"
            "model = load_embedded_model(_SPEC, base64.b64decode(_ARCHIVE))\n"
            "predict = model.predict\n"
            "predict_scores = model.predict_scores\n"
            "input_columns = model.input_columns\n"
            "classes = model.classes\n\n"
            "if __name__ == '__main__':\n"
            "    standalone_main(model)\n"
        )
        (staging / "model.py").write_text(runtime + embedded, encoding="utf-8")
        staging.rename(destination)


def train(args):
    columns, rows = read_csv(args.data)
    if args.target not in columns:
        raise ValueError(f"target column not found: {args.target!r}")
    input_columns = [column for column in columns if column != args.target]
    if not input_columns:
        raise ValueError("at least one feature column is required")
    if len(rows) < 2:
        raise ValueError("training requires at least two data rows")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if Path(args.out).exists():
        raise ValueError(f"model output already exists: {args.out}")
    raw = numeric_columns(columns, rows, input_columns, args.data)
    if args.task == "classification":
        targets, classes = classification_targets(columns, rows, args.target, args.data)
    else:
        targets = numeric_columns(columns, rows, [args.target], args.data)
        classes = []

    fit = fit_opus if args.engine == "opus" else fit_origin
    graph, weights, donor_info, info = fit(raw, targets, args, input_columns)
    spec = {
        "format": "origin",
        "version": FORMAT_VERSION,
        "task": args.task,
        "input_columns": input_columns,
        "target": args.target,
        "classes": classes,
        "training_rows": len(rows),
        "seed": args.seed,
        "donors": donor_info,
        "networks": graph,
        "engine_name": args.engine,
        "engine": info,
    }
    Model(spec, weights).predict_scores(raw[:1])
    export_model(args.out, spec, weights)
    params = sum(np.asarray(array).size for array in weights.values())
    print(f"Wrote model.json, weights.npz, and standalone model.py to {args.out} ({params:,} parameters).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="generate a network from a labeled CSV")
    training.add_argument("--data", required=True, help="labeled CSV path")
    training.add_argument("--target", required=True, help="target column name")
    training.add_argument("--task", choices=("classification", "regression"), required=True)
    training.add_argument("--out", required=True, help="new directory for the exported model")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--engine", choices=("origin", "opus"), default="origin", help="network generator (default: origin)")
    training.add_argument("--donor", action="append", default=[], help="reusable ORIGIN model; repeat to combine several")
    training.add_argument("--donor-layer", choices=("hidden", "output"), default="hidden", help="use the last hidden layer or output scores")

    prediction = commands.add_parser("predict", help="apply an exported model to an input CSV")
    prediction.add_argument("--model", required=True, help="directory containing model.json and weights.npz")
    add_prediction_arguments(prediction)

    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args)
        else:
            model = load_model(args.model)
            predict_csv(model, args.data, args.out, args.prediction_column)
    except (ValueError, OSError, KeyError, TypeError, csv.Error, ImportError, np.linalg.LinAlgError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
