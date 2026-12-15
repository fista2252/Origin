"""End-to-end checks for CSV training, portable inference, and donor reuse."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from runtime import load_model


PROJECT = Path(__file__).resolve().parent


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="origin-test-")
        cls.addClassCleanup(scratch.cleanup)
        cls.directory = Path(scratch.name)
        cls.training = cls.directory / "train.csv"
        cls.reverse = cls.directory / "reverse.csv"
        cls.inputs = cls.directory / "inputs.csv"
        data = [(x, z, "10" if x > 0 else "2") for z in range(3) for x in (-3, -1, 1, 3)]
        cls.write_csv(cls.training, [("x", "z", "label"), *data])
        cls.write_csv(cls.reverse, [("z", "x", "label"), *((z, x, label) for x, z, label in data)])
        cls.write_csv(cls.inputs, [("z", "x"), (2, -2), (0, 2)])

    @staticmethod
    def write_csv(path, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)

    def run_python(self, *command):
        process = subprocess.run(
            [sys.executable, "-I", *map(str, command)],
            cwd=self.directory, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        return process

    def run_cli(self, *arguments, success=True):
        # The project command needs its sibling source modules on sys.path.
        process = subprocess.run(
            [sys.executable, str(PROJECT / "origin.py"), *map(str, arguments)],
            cwd=self.directory, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(process.returncode, 0 if success else 2, process.stderr)
        return process

    def train(self, destination, data, *options):
        model = self.directory / destination
        self.run_cli("train", "--data", data, "--out", model, "--target", "label",
                     "--task", "classification", *options)
        return model

    def verify_standalone(self, directory):
        copied = self.directory / "isolated.py"
        shutil.copyfile(directory / "model.py", copied)
        standalone = self.run_python(copied, "--data", self.inputs).stdout
        package = self.run_cli("predict", "--model", directory, "--data", self.inputs).stdout
        self.assertEqual(standalone, package)
        self.assertEqual(list(csv.reader(package.splitlines())), [
            ["z", "x", "prediction"], ["2", "-2", "2"], ["0", "2", "10"],
        ])

    def test_classification_and_standalone_export(self):
        model = self.train("classifier", self.training)
        self.assertEqual(load_model(model).classes, ("2", "10"))
        self.verify_standalone(model)

    def test_regression_example(self):
        model = self.directory / "resistor"
        self.run_cli("train", "--data", PROJECT / "examples/resistor_train.csv", "--out", model,
                     "--target", "voltage_v", "--task", "regression")
        result = self.run_python(model / "model.py", "--data", PROJECT / "examples/resistor_input.csv")
        rows = list(csv.DictReader(result.stdout.splitlines()))
        np.testing.assert_allclose([float(row["prediction"]) for row in rows], [3, 9, 15], atol=1e-4)

    def test_invalid_csv_does_not_export_model(self):
        data = self.directory / "invalid.csv"
        self.write_csv(data, [("x", "label"), ("NaN", "2"), (1, "10")])
        model = self.directory / "invalid-model"
        error = self.run_cli("train", "--data", data, "--out", model, "--target", "label",
                             "--task", "classification", success=False)
        self.assertIn("column 'x' needs a finite number", error.stderr)
        self.assertFalse(model.exists())

    def test_transfer_with_two_original_networks(self):
        donor = self.train("donor-a", self.training)
        other = self.train("donor-b", self.reverse)
        model = self.train("fused", self.training, "--donor", donor, "--donor", other)
        manifest = json.loads((model / "model.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["donors"]), 2)
        self.assertEqual(len(manifest["networks"][-1]["features"]), 2)
        self.verify_standalone(model)

    def test_opus_transfer_exports_one_network(self):
        donor = self.train("opus-donor-a", self.training, "--engine", "opus")
        other = self.train("opus-donor-b", self.reverse, "--engine", "opus")
        model = self.train("opus-fused", self.training, "--engine", "opus", "--donor", donor, "--donor", other)
        trained = load_model(model)
        self.assertEqual(trained.spec["engine_name"], "opus")
        self.assertEqual(len(trained.spec["donors"]), 2)
        self.assertEqual(len(trained.spec["networks"]), 1)
        self.assertEqual(set(trained.weights), {"W0", "b0", "W1", "b1"})
        self.verify_standalone(model)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency not installed")
    def test_torchscript_round_trip(self):
        import torch
        from export_torch import export_torchscript

        donor = self.train("torch-donor", self.reverse)
        model = load_model(self.train("torch-fused", self.training, "--donor", donor))
        path = self.directory / "network.pt"
        export_torchscript(model, path)
        reloaded = torch.jit.load(str(path))
        x = torch.tensor([[1.0, 2.0], [-2.0, 1.0], [0.5, 0.5], [1.2, 3.4]], dtype=torch.float64)
        np.testing.assert_allclose(reloaded(x).detach().numpy(), model.predict_scores(x.numpy()), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
