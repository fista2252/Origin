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


# Embedded model manifest and weights.
import base64

_SPEC = '{\n  "format": "origin",\n  "version": 1,\n  "task": "regression",\n  "input_columns": [\n    "log10_frequency_hz",\n    "attack_angle_degrees",\n    "chord_length_m",\n    "free_stream_velocity_m_s",\n    "log10_displacement_thickness_m"\n  ],\n  "target": "target",\n  "classes": [],\n  "training_rows": 1133,\n  "seed": 1931,\n  "donors": [],\n  "networks": [\n    {\n      "raw": [\n        0,\n        1,\n        2,\n        3,\n        4\n      ],\n      "features": [],\n      "layers": [\n        [\n          "W0",\n          "b0"\n        ],\n        [\n          "W1",\n          "b1"\n        ]\n      ]\n    }\n  ],\n  "engine_name": "origin",\n  "engine": {\n    "family": "relu",\n    "option": true,\n    "regularization": 1e-06,\n    "validation_score": 0.057951144493615166,\n    "validation_examples": 249,\n    "layers": 2,\n    "parameters": 2710,\n    "optimizer_steps": 0\n  }\n}'
_ARCHIVE = (
    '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'
    'QK2G113oSRfAGjKg5tIYCDBRUm9I5aKu38DdbRr1oLZEdd/SkgFQ9RZrYO57D5Yq+ljB/A6Prxh3u9z4FnVjQ8+pvi6FIPXQ18/G'
    '3+C80buTt88MInfZmH9bfwPGvTDI3Sn8FitEmiVdl/bCz5FeS34henDlomJfLq1hrHbw0D3VOITibgtm913KQuFnm3IERd5BrJBq'
    'Q2hmDzqxTmRIv2hF7dggX8akOojo6BWRHq1FC3lm+f7CTkzOaxWyzCPxSsJAWVRdByo26W7Ku9H5aztOCuXRH9A/QPsctnTh+eSh'
    'n5zlq3F/dVmE4MJEEN8duKxqdTJur+iejk+rgsCH/t0nsivxVsNU/cLoLqCohSj95PcBVVLi6gr4arDyYC5xSywLkh8zJklk9gLD'
    '3SPLNrCPwO5eLYnbWh1YoHKL68S2jxB3q0KgxKIW9LseVPnGDeMl00Rdk4l+1Guz8tLrmcSHVhNuctotOC+90blz63Ucr3MJXNlu'
    'hpuv9O6bOJgBZTXaNbUyLbD31KBGVc0g0PnS+dL50vnS+X6dfLO9M/awuI/+a175FCNV/MX71PnPelo6GnqgUed3+9D7+mv09Q9Q'
    'SwMELQAAAAgAAAAhAA67k6L//////////wYAFABiMC5ucHkBABAAmAwAAAAAAAAyCwAAAAAAAJ1W+TuV7Rbe7LCxt/ZkY5u2oUTy'
    'pZHC+0SFPnwlpdKIjVISDSiSChlSSQPN5iaJSknPIupTCJkqw2fMLEMyO51zvOcPOM8v61rPfa/7vtZ63uu9VrTNJuv1W0UoRynH'
    'tZyF3k5eWisEWkYuBlq6Ai2Xg16HvfZ47Dro5Sz89/3aPfu9hb/vvd32eAp/5/MWGyzX1dYV+Av+7yN1wKyih3JIEWqMCucbfO/H'
    '4SInB1NujWA9r96QqA3ScD5dua2ih4lmeGiGR8zwiBkemuFBakOqn1YPD4JMxhN35c0CyszhZ9UWex3mokFNYcaeqEa8I8kSB9nw'
    '/8eLOK2UyVvaiqUf0FPWiLLR0H94/bjBIfGxoE4J1uTNr9aVZ4DnrUFl6W2DeGf8SacLRUzk8UIukm0/hh1ZIrfeuKsC/YOesfkT'
    'NkwxPM3dMijwIFK4+3wnDUUXlnVY51Jh6KP/bkYFHVl+MDVaJs5Exh0iTayYaZzwdcOl632iSLxjc67XHBa8TQk7lZZOBW6y24vb'
    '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'
    'AAQABADQAAAAEyQAAAAA'
)
model = load_embedded_model(_SPEC, base64.b64decode(_ARCHIVE))
predict = model.predict
predict_scores = model.predict_scores
input_columns = model.input_columns
classes = model.classes

if __name__ == '__main__':
    standalone_main(model)
