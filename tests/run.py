"""Run all tests without pytest: python tests/run.py [name of one file]"""
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
files = [Path(sys.argv[1]).stem] if len(sys.argv) > 1 else sorted(p.stem for p in HERE.glob("test_*.py"))
failed = 0
for name in files:
    module = importlib.import_module(name)
    for test in [t for t in vars(module) if t.startswith("test_")]:
        start = time.perf_counter()
        try:
            getattr(module, test)()
            word = "ok"
        except Exception as e:                           # noqa: BLE001
            word, failed = f"FAILED  {type(e).__name__}: {str(e)[:400]}", failed + 1
        print(f"{name}.{test}  {time.perf_counter() - start:.1f} s  {word}", flush=True)
print("all passed" if not failed else f"{failed} failed")
sys.exit(bool(failed))
