"""Check whether the 45–46 frozen source and claimed evidence bundle are present.

Run from any directory: python audits/45_46_evidence_completeness_audit/audit.py
This is a repository packaging check, not a model reproduction.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
EXP = HERE / "experiments" / "45_46_circuit_analysis"
SEEDS = (6101, 6107, 6113, 6119)
EXPECTED = [
    *(EXP / f"rows_{seed}.csv" for seed in SEEDS),
    *(EXP / f"checks_{seed}.json" for seed in SEEDS),
    *(EXP / f"{kind}_{arch}.npz" for kind in ("export", "probe") for arch in ("mlp", "cnn")),
]

def main() -> int:
    manifest = EXP / "FREEZE.sha256"
    if not manifest.exists():
        print("BLOCKED: FREEZE.sha256 missing")
        return 2
    bad = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        path = EXP / name.strip()
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "MISSING"
        status = "OK" if actual == digest else f"MISMATCH expected={digest} actual={actual}"
        print(f"FREEZE {name.strip()}: {status}")
        if actual != digest:
            bad.append(name.strip())
    missing = [str(p.relative_to(HERE)) for p in EXPECTED if not p.is_file()]
    print(f"EVIDENCE present={len(EXPECTED)-len(missing)}/{len(EXPECTED)} missing={len(missing)}")
    for name in missing:
        print(f"MISSING {name}")
    return 1 if bad or missing else 0

if __name__ == "__main__":
    raise SystemExit(main())
