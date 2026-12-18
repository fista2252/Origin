#!/usr/bin/env python3
"""Validate ORIGIN public checkpoint-candidate manifests; never loads model code."""
import argparse
import hashlib
import json
import re
from pathlib import Path

REQUIRED = {"id", "dataset", "task_family", "architecture", "record_url",
            "archive_filename", "archive_size_bytes", "published_md5",
            "snapshot_epochs", "license_status", "strict_h1_eligible", "blockers"}

def validate(data, root=None):
    errors, warnings = [], []
    if data.get("schema_version") != 1:
        errors.append("unsupported schema_version")
    if not isinstance(data.get("candidates"), list) or not data["candidates"]:
        errors.append("candidates must be a non-empty list")
        return errors, warnings
    seen = set()
    for i, c in enumerate(data["candidates"]):
        missing = REQUIRED - set(c)
        if missing:
            errors.append(f"candidate[{i}] missing: {sorted(missing)}")
            continue
        if c["id"] in seen:
            errors.append(f"duplicate candidate id: {c['id']}")
        seen.add(c["id"])
        if not isinstance(c["archive_size_bytes"], int) or c["archive_size_bytes"] <= 0:
            errors.append(f"{c['id']}: invalid archive_size_bytes")
        if not re.fullmatch(r"[0-9a-f]{32}", c["published_md5"]):
            errors.append(f"{c['id']}: invalid MD5 format")
        epochs = c["snapshot_epochs"]
        if not isinstance(epochs, list) or not epochs or any(not isinstance(x, int) for x in epochs):
            errors.append(f"{c['id']}: snapshot_epochs must be non-empty integers")
        elif len(epochs) > 1:
            warnings.append(f"{c['id']}: {len(epochs)} epoch snapshots are not independent lineages")
        if c.get("strict_h1_eligible") is True:
            if c.get("lineage_ids_available") is not True:
                errors.append(f"{c['id']}: cannot be H1 eligible without verified lineage IDs")
            if "verified" not in str(c["license_status"]).lower():
                errors.append(f"{c['id']}: cannot be H1 eligible without verified license")
        if root is not None:
            archive = Path(root) / c["archive_filename"]
            if archive.exists():
                digest = hashlib.md5(archive.read_bytes()).hexdigest()
                if digest != c["published_md5"]:
                    errors.append(f"{c['id']}: archive MD5 mismatch: {digest}")
            else:
                warnings.append(f"{c['id']}: archive not present locally")
    return errors, warnings

def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--archive-dir", type=Path)
    a = p.parse_args()
    data = json.loads(a.manifest.read_text())
    errors, warnings = validate(data, a.archive_dir)
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    print(f"candidates={len(data.get('candidates', []))} errors={len(errors)} warnings={len(warnings)}")
    raise SystemExit(1 if errors else 0)

if __name__ == "__main__":
    main()
