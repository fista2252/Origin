"""Strict H1 corpus gate. Metadata-only; never loads checkpoint objects."""
from pathlib import Path
import hashlib
import re

MD5_RE = re.compile(r"^[0-9a-f]{32}$")

def validate_candidate(c, archive_dir=None):
    errors, warnings = [], []
    required_true = (
        "record_license_verified", "architecture_schema_verified",
        "lineage_mapping_verified", "source_target_split_verified",
        "archive_checksum_verified",
    )
    for key in required_true:
        if c.get(key) is not True:
            errors.append(f"{key} must be true")
    source = c.get("source_lineage_ids")
    target = c.get("target_lineage_ids")
    if not isinstance(source, list) or len(set(source)) < 5:
        errors.append("at least five unique source lineages required")
    if not isinstance(target, list) or len(set(target)) < 3:
        errors.append("at least three unique target lineages required")
    if isinstance(source, list) and isinstance(target, list):
        overlap = set(source) & set(target)
        if overlap:
            errors.append(f"source/target lineage overlap: {sorted(overlap)}")
    filename = c.get("archive_filename")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename in (".", ".."):
        errors.append("archive_filename must be a plain basename")
    expected = c.get("published_md5")
    if not isinstance(expected, str) or not MD5_RE.fullmatch(expected):
        errors.append("published_md5 must be 32 lowercase hex characters")
    if archive_dir is not None and not errors:
        path = Path(archive_dir) / filename
        if not path.is_file():
            errors.append("archive file missing")
        else:
            digest = hashlib.md5()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                errors.append("archive MD5 mismatch")
    return errors, warnings

def h1_eligible(c, archive_dir=None):
    return not validate_candidate(c, archive_dir)[0]
