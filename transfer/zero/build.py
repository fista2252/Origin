"""Compile a digit subset from one trained binary-partition network."""

import argparse
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def compile_head(codes, positive):
    """Return affine layers whose scalar output is max(positive) - max(negative)."""
    codes = np.asarray(codes, dtype=np.float32)
    signed_codes = 2 * codes - 1
    positive = sorted(set(positive))
    if not positive or len(positive) == len(codes) or any(d < 0 or d >= len(codes) for d in positive):
        raise ValueError("Choose a nonempty proper subset of the digit labels 0 through 9.")
    negative = [d for d in range(len(codes)) if d not in positive]
    groups = [list(signed_codes[positive]), list(signed_codes[negative])]
    layers = []
    while any(len(group) > 1 for group in groups):
        width = sum(3 * (len(group) // 2) + 2 * (len(group) % 2) for group in groups)
        columns = []
        next_groups = []
        for group in groups:
            next_group = []
            for i in range(0, len(group), 2):
                a = group[i]
                result = np.zeros(width, dtype=np.float32)
                start = len(columns)
                if i + 1 < len(group):
                    b = group[i + 1]
                    columns.extend((a - b, b, -b))
                    result[start:start + 3] = (1, 1, -1)
                else:
                    columns.extend((a, -a))
                    result[start:start + 2] = (1, -1)
                next_group.append(result)
            next_groups.append(next_group)
        layers.append((np.stack(columns, axis=1), np.zeros(width, dtype=np.float32)))
        groups = next_groups
    margin = (groups[0][0] - groups[1][0])[:, None]
    layers.append((margin, np.zeros(1, dtype=np.float32)))
    return layers


def compile_group(source_path, positive, out_path):
    with np.load(source_path, allow_pickle=False) as source:
        codes = source["codes"]
        trunk = [(source["w0"], source["b0"]), (source["w1"], source["b1"])]
        auxiliary_weight, auxiliary_bias = source["w2"], source["b2"]
    first, *rest = compile_head(codes, positive)
    layers = trunk + [(auxiliary_weight @ first[0], auxiliary_bias @ first[0] + first[1])] + rest
    arrays = {}
    for index, (weight, bias) in enumerate(layers):
        arrays[f"w{index}"] = weight
        arrays[f"b{index}"] = bias
    with Path(out_path).open("wb") as output:
        np.savez_compressed(output, **arrays)
    return sum(array.size for array in arrays.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", required=True, help="Comma-separated digit labels")
    parser.add_argument("--source", type=Path, default=HERE / "source.npz")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        positive = [int(value) for value in args.positive.split(",")]
        count = compile_group(args.source, positive, args.out)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {args.out} ({count:,} parameters)")


if __name__ == "__main__":
    main()
