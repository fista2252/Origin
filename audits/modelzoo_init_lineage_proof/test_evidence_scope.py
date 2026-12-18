#!/usr/bin/env python3
"""Static guard for the evidentiary scope of the prior initializer audit.

This file intentionally does not import PyTorch, upstream code, or checkpoint
artifacts. It records the key interface fact: the old hash function takes only
a seed, so its two invocations cannot encode dataset-specific execution.
"""
import ast
from pathlib import Path
import unittest


def function_arguments(source: str, function_name: str):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return [arg.arg for arg in node.args.args]
    raise ValueError(f"function not found: {function_name}")


class EvidenceScopeTests(unittest.TestCase):
    def test_old_hash_function_has_no_dataset_input(self):
        source = Path(__file__).with_name("prior_audit_source_excerpt.py").read_text()
        self.assertEqual(function_arguments(source, "initialized_state_hash"), ["seed"])

    def test_same_seed_pair_is_two_calls_to_same_function(self):
        source = Path(__file__).with_name("prior_audit_source_excerpt.py").read_text()
        tree = ast.parse(source)
        run_node = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == "run")
        calls = [n for n in ast.walk(run_node)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "initialized_state_hash"]
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(all(len(call.args) == 1 for call in calls))


if __name__ == "__main__":
    unittest.main()
