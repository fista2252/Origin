"""NumPy inference and CSV handling shared by ORIGIN and standalone exports."""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


FORMAT_VERSION = 1


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            columns = [value.strip() for value in next(reader)]
        except StopIteration:
            raise ValueError(f"{path}: CSV is empty") from None
        if not columns or not all(columns) or len(set(columns)) != len(columns):
            raise ValueError(f"{path}: headers must be nonempty and unique")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"{path}:{reader.line_num}: expected {len(columns)} cells")
            rows.append((reader.line_num, row))
        if not rows:
            raise ValueError(f"{path}: CSV has no data rows")
        return columns, rows


def numeric_columns(columns, rows, wanted, source):
    missing = [name for name in wanted if name not in columns]
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")
    positions = [columns.index(name) for name in wanted]
    values = np.empty((len(rows), len(positions)), dtype=np.float64)
    for index, (line_number, row) in enumerate(rows):
        for j, (position, name) in enumerate(zip(positions, wanted)):
            try:
                number = float(row[position])
                if math.isfinite(number):
                    values[index, j] = number
                    continue
            except ValueError:
                pass
            raise ValueError(f"{source}:{line_number}: column {name!r} needs a finite number")
    return values


class Model:
    def __init__(self, spec, weights):
        self.spec = spec
        self.weights = weights
        if spec.get("format") != "origin" or spec.get("version") != FORMAT_VERSION:
            raise ValueError("unsupported ORIGIN model format")
        self.input_columns = tuple(spec["input_columns"])
        self.classes = tuple(spec.get("classes", []))
        if not self.input_columns or len(set(self.input_columns)) != len(self.input_columns):
            raise ValueError("model input columns must be nonempty and unique")
        if spec["task"] not in {"classification", "regression"}:
            raise ValueError("unsupported ORIGIN model task")
        if spec["task"] == "classification" and len(self.classes) < 2:
            raise ValueError("classifiers must have at least two class labels")
        self._networks = []
        widths = []
        for network in spec["networks"]:
            raw = network["raw"]
            if any(not 0 <= j < len(self.input_columns) for j in raw):
                raise ValueError("model contains an invalid input index")
            width = len(raw)
            for node, layer in network["features"]:
                if not 0 <= node < len(widths) or not 0 <= layer < len(widths[node]):
                    raise ValueError("model contains an invalid feature reference")
                width += widths[node][layer]
            layers = []
            layer_widths = []
            for weight_name, bias_name in network["layers"]:
                weight = np.asarray(weights[weight_name], dtype=np.float64)
                bias = np.asarray(weights[bias_name], dtype=np.float64).reshape(-1)
                if weight.ndim != 2 or weight.shape != (width, bias.size) or not bias.size:
                    raise ValueError(f"model contains incompatible weight shapes for {weight_name}")
                if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                    raise ValueError(f"model contains non-finite parameters for {weight_name}")
                width = bias.size
                layers.append((weight, bias))
                layer_widths.append(width)
            if not layers:
                raise ValueError("model network has no layers")
            self._networks.append((raw, network["features"], layers))
            widths.append(layer_widths)
        expected = len(self.classes) if spec["task"] == "classification" else 1
        if not widths or widths[-1][-1] != expected:
            raise ValueError("model output width does not match its task")

    def activations(self, data):
        data = np.asarray(data, dtype=np.float64)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.ndim != 2 or data.shape[1] != len(self.input_columns):
            raise ValueError(f"expected {len(self.input_columns)} numeric features per row")
        if not np.isfinite(data).all():
            raise ValueError("input values must be finite")
        outputs = []
        with np.errstate(over="ignore", invalid="ignore"):
            for raw, features, layers in self._networks:
                parts = [data[:, raw]]
                parts.extend(outputs[node][layer] for node, layer in features)
                value = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
                history = []
                for layer, (weight, bias) in enumerate(layers):
                    value = value @ weight + bias
                    if layer + 1 < len(layers):
                        np.maximum(value, 0, out=value)
                    if not np.isfinite(value).all():
                        raise ValueError("model produced non-finite activations")
                    history.append(value)
                outputs.append(history)
        return outputs

    def predict_scores(self, data):
        return self.activations(data)[-1][-1]

    def predict(self, data):
        scores = self.predict_scores(data)
        if self.spec["task"] == "classification":
            return np.asarray(self.classes)[scores.argmax(axis=1)]
        return scores[:, 0]


def load_model(path):
    path = Path(path)
    manifest = path / "model.json" if path.is_dir() else path
    with manifest.open(encoding="utf-8") as source:
        spec = json.load(source)
    with np.load(manifest.with_name("weights.npz"), allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}
    return Model(spec, weights)


def load_embedded_model(spec_json, archive_bytes):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}
    return Model(json.loads(spec_json), weights)


def predict_csv(model, path, destination, prediction_column="prediction"):
    columns, rows = read_csv(path)
    if not prediction_column.strip() or prediction_column in columns:
        raise ValueError(f"prediction column {prediction_column!r} must be new and nonempty")
    features = numeric_columns(columns, rows, model.input_columns, path)
    predictions = model.predict(features).tolist()

    def write(stream):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*columns, prediction_column])
        writer.writerows([*row, prediction] for (_, row), prediction in zip(rows, predictions))

    if destination is None or str(destination) == "-":
        write(sys.stdout)
    else:
        destination = Path(destination)
        if Path(path).resolve() == destination.resolve():
            raise ValueError("prediction output would overwrite the input CSV")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                write(stream)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def add_prediction_arguments(parser):
    parser.add_argument("--data", required=True, help="input CSV with feature headers")
    parser.add_argument("--out", default="-", help="prediction CSV path (default: stdout)")
    parser.add_argument("--prediction-column", default="prediction", help="name for the new column")


def standalone_main(model):
    parser = argparse.ArgumentParser(description="Predict on a CSV with this ORIGIN model.")
    add_prediction_arguments(parser)
    args = parser.parse_args()
    try:
        predict_csv(model, args.data, args.out, args.prediction_column)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"error: {error}\n")
