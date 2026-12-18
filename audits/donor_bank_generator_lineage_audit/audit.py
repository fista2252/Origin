"""Static provenance checks for experiment 09's donor-bank generator."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments" / "09_donor_compiler" / "source.py"
PROTOCOL = ROOT / "experiments" / "09_donor_compiler" / "PROTOCOL.md"


def inspect():
    source = SOURCE.read_text(encoding="utf-8")
    protocol = PROTOCOL.read_text(encoding="utf-8")
    findings = {
        "relevant_truth_seed": bool(re.search(r"truths\(x,\s*1103\)", source)),
        "unrelated_truth_seed": bool(re.search(r"truths\(x,\s*2203\)", source)),
        "shared_input_count": bool(re.search(r"uniform\(rng,\s*24_576\)", source)),
        "shared_initialization_seed": bool(re.search(r"torch\.manual_seed\(8869\)", source)),
        "shared_minibatch_rng": bool(re.search(r"default_rng\(3209\)", source)),
        "twelve_donor_generator": "DONORS = 12" in source,
        "truth_generator_jointly_samples_donors": "directions = rng.normal(size=(DIM, DONORS, 4))" in source,
        "protocol_names_only_two_truth_seeds": all(s in protocol for s in ("1103", "2203")),
    }
    return findings


def main():
    findings = inspect()
    for name, passed in findings.items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    if not all(findings.values()):
        raise SystemExit(1)
    print("Static lineage audit passed. This is not a training or scoring reproduction.")


if __name__ == "__main__":
    main()
