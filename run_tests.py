"""Run the archived experiment test suites in separate processes."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    failed = []
    for directory in sorted((root / 'experiments').iterdir()):
        if not directory.is_dir():
            continue
        args = ['tests'] if (directory / 'tests.py').exists() else ['discover']
        print(f'\n=== {directory.name} ===', flush=True)
        result = subprocess.run([sys.executable, '-m', 'unittest', *args, '-v'], cwd=directory, env=env)
        if result.returncode:
            failed.append(directory.name)
    print('\nFailed suites:', ', '.join(failed) if failed else 'none')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
