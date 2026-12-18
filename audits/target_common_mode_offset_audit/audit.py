"""Static AST check for scalar target-offset broadcasting in Experiment 09."""
import ast
import sys
from pathlib import Path


def find_common_mode_offset(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (isinstance(fn, ast.Attribute) and fn.attr == "uniform"
                and isinstance(fn.value, ast.Name) and fn.value.id == "rng"
                and len(node.args) == 2 and not node.keywords):
            values = []
            for arg in node.args:
                try:
                    values.append(ast.literal_eval(arg))
                except (ValueError, TypeError):
                    values.append(None)
            if values == [-0.35, 0.35]:
                hits.append(node.lineno)
    return hits


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "experiments/09_donor_compiler/benchmark.py"
    lines = find_common_mode_offset(target)
    if not lines:
        raise SystemExit("No matching scalar rng.uniform(-0.35, 0.35) call found; inspect manually.")
    print(f"Found scalar common-mode offset at line(s): {', '.join(map(str, lines))}")
    print("No size argument: NumPy broadcasts one offset over the episode target vector.")
