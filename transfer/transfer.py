"""Generate and score bundled optical-digits transfer tasks."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PRIMES = (2, 3, 5, 7)
TARGET_DIGITS = (5, 6, 7, 8, 9)


def digits(text):
    try:
        result = tuple(sorted(int(value.strip()) for value in text.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("enter a comma-separated list of integers") from exc
    if len(set(result)) != len(result) or any(value < 0 or value > 9 for value in result):
        raise argparse.ArgumentTypeError("digits must be distinct and between 0 and 9")
    return result


def run_directory(output, name):
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output = ROOT / "runs" / f"{name}-{stamp}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def report(output, result):
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Accuracy {result['accuracy']:.2%} on {result['evaluation_rows']} held-out rows")
    if "balanced_accuracy" in result:
        print(f"Balanced accuracy {result['balanced_accuracy']:.2%}")
    print(f"Generated weights in {result['model']}")
    print(f"Run files in {output}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def zero_shot(positive, out):
    from zero.build import compile_group
    from zero.predict import score

    output = run_directory(out, "zero")
    model = output / "model.npz"
    source = ROOT / "zero" / "source.npz"
    source_hash = digest(source)
    start = perf_counter()
    compile_group(source, positive, model)
    build_seconds = perf_counter() - start
    rows = np.loadtxt(DATA / "digits.csv.gz", delimiter=",", dtype=np.float32)
    evaluation_ids = np.load(ROOT / "zero" / "test_rows.npy", allow_pickle=False)
    test = rows[evaluation_ids]
    np.save(output / "evaluation.npy", test[:, :64], allow_pickle=False)
    margins = score(model, test[:, :64])
    expected = np.isin(test[:, 64], positive)
    predictions = margins >= 0
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_row", "digit", "expected", "prediction", "margin"))
        writer.writerows(
            (int(row_id), int(row[64]), int(label), int(pred), float(margin))
            for row_id, row, label, pred, margin in
            zip(evaluation_ids, test, expected, predictions, margins, strict=True)
        )
    recall = np.mean(predictions[expected])
    specificity = np.mean(~predictions[~expected])
    report(output, {
        "task": "zero-shot digit-group membership",
        "positive_digits": list(positive),
        "target_support_rows": 0,
        "evaluation_rows": len(test),
        "accuracy": float(np.mean(predictions == expected)),
        "balanced_accuracy": float((recall + specificity) / 2),
        "build_seconds": build_seconds,
        "model": model.name,
        "model_sha256": digest(model),
        "donor_sha256": source_hash,
        "donor_unchanged": digest(source) == source_hash,
    })


def select_rows(source, destination, classes, shots=None):
    counts = dict.fromkeys(classes, 0)
    targets = []
    with source.open(newline="", encoding="utf-8-sig") as src:
        with destination.open("w", newline="", encoding="utf-8") as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst)
            header = next(reader)
            target_index = header.index("target")
            writer.writerow(header)
            for row in reader:
                target = int(row[target_index])
                if target not in counts or (shots is not None and counts[target] >= shots):
                    continue
                counts[target] += 1
                targets.append(target)
                writer.writerow(row)
    if min(counts.values()) < (shots or 1):
        raise ValueError(f"{source.name} has too few rows for the requested classes")
    return np.array(targets, dtype=int)


def few_shot(classes, shots, method, out):
    if importlib.util.find_spec("torch") is None:
        raise ValueError("few-shot generation needs PyTorch. See README.md for installation.")
    output = run_directory(out, "few")
    support = output / "support.csv"
    evaluation = output / "evaluation.csv"
    model = output / "model.pt"
    predictions_file = output / "predictions.csv"
    support_labels = select_rows(
        DATA / "digits_transfer_support.csv", support, classes, shots=shots
    )
    query_labels = select_rows(DATA / "digits_transfer_blind.csv", evaluation, classes)
    with evaluation.open(newline="", encoding="utf-8") as stream:
        evaluation_rows = list(csv.reader(stream))
    target_index = evaluation_rows[0].index("target")
    with evaluation.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(
            row[:target_index] + row[target_index + 1:] for row in evaluation_rows
        )
    lane = ROOT / "fewshot"
    donor = lane / ("donor_reconstruct.pt" if method == "reconstruction" else "donor.pt")
    donor_hash = digest(donor)
    command = [sys.executable, str(lane / "generate.py")]
    builder = command + ["build", "--donor", str(donor)]
    prior = lane / "reconstruct_opus_prior.npy"
    if method == "reconstruction":
        builder += ["--opus-prior", str(prior)]
    start = perf_counter()
    subprocess.run(builder + ["--support", str(support), "--output", str(model)], check=True)
    build_seconds = perf_counter() - start
    subprocess.run(
        command + ["predict", "--model", str(model), "--input", str(evaluation),
                   "--output", str(predictions_file)],
        check=True,
    )
    with predictions_file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        prediction_columns = reader.fieldnames
        predictions = list(reader)
    if len(predictions) != len(query_labels):
        raise ValueError("prediction count does not match evaluation row count")
    correct = [int(row["prediction"]) == label
               for row, label in zip(predictions, query_labels, strict=True)]
    with predictions_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["query_row", "target"] + prediction_columns)
        writer.writeheader()
        for index, (row, label) in enumerate(zip(predictions, query_labels, strict=True)):
            writer.writerow({"query_row": index, "target": int(label), **row})
    report(output, {
        "task": "few-shot digit classification",
        "method": method,
        "digits": list(classes),
        "shots_per_digit": shots,
        "target_support_rows": len(support_labels),
        "evaluation_rows": len(query_labels),
        "accuracy": float(np.mean(correct)),
        "build_seconds": build_seconds,
        "model": model.name,
        "model_sha256": digest(model),
        "donor_sha256": donor_hash,
        "donor_unchanged": digest(donor) == donor_hash,
        **({"source_prior_sha256": digest(prior)} if method == "reconstruction" else {}),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    zero = commands.add_parser("zero", help="compile a binary digit group without target examples")
    zero.add_argument("--positive", type=digits, default=PRIMES)
    zero.add_argument("--out", type=Path, help="new directory for run files")
    few = commands.add_parser("few", help="generate a classifier from labeled support rows")
    few.add_argument("--classes", type=digits, default=TARGET_DIGITS)
    few.add_argument("--shots", type=int, choices=(1, 3, 5), default=5)
    few.add_argument("--method", choices=("original", "reconstruction"), default="original",
                     help="original trained CNN and ridge head, or reconstruction donor and covariance head")
    few.add_argument("--out", type=Path, help="new directory for run files")
    commands.add_parser("menu", help="choose a task interactively")
    args = parser.parse_args()
    if args.command in (None, "menu"):
        print("ORIGIN Transfer\n")
        print("1  Zero-shot digit-group membership")
        print("2  Few-shot classification of digits 5-9\n")
        try:
            choice = input("Choose 1 or 2: ").strip()
            if choice == "1":
                value = input("Positive digits [2,3,5,7]: ").strip()
                args = parser.parse_args(["zero", "--positive", value] if value else ["zero"])
            elif choice == "2":
                classes = input("Target digits [5,6,7,8,9]: ").strip() or "5,6,7,8,9"
                shots = input("Examples per digit (1, 3 or 5) [5]: ").strip() or "5"
                method = input("Method (original or reconstruction) [original]: ").strip() or "original"
                args = parser.parse_args(["few", "--classes", classes, "--shots", shots,
                                          "--method", method])
            else:
                parser.error("choose 1 or 2")
        except EOFError:
            parser.error("menu input ended before a task was selected")
    try:
        if args.command == "zero":
            if not 1 <= len(args.positive) <= 9:
                parser.error("choose one to nine positive digits")
            zero_shot(args.positive, args.out)
        elif args.command == "few":
            if len(args.classes) < 2 or not set(args.classes).issubset(TARGET_DIGITS):
                parser.error("choose at least two distinct target digits from 5 through 9")
            few_shot(args.classes, args.shots, args.method, args.out)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"ORIGIN Transfer: {exc}\n")


if __name__ == "__main__":
    main()
