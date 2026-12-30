"""Syntax, dependency and import checks for Assignment 3 (writes no files itself)."""
import builtins
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.platform()}")
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    for path in files:
        source = path.read_text(encoding="utf-8")
        builtins.compile(source, str(path), "exec")
        print(f"SYNTAX OK  {path.relative_to(ROOT).as_posix()}  ({len(source.splitlines())} lines)")
    print(f"All {len(files)} source/test/check files compiled with builtins.compile (no syntax errors).")

    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn
    import torch
    import wfdb
    import cryptography
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305  # noqa: F401
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: F401

    print(f"torch=={torch.__version__}")
    print(f"numpy=={numpy.__version__}")
    print(f"pandas=={pandas.__version__}")
    print(f"scipy=={scipy.__version__}")
    print(f"scikit-learn=={sklearn.__version__}")
    print(f"matplotlib=={matplotlib.__version__}")
    print(f"wfdb=={wfdb.__version__}")
    print(f"cryptography=={cryptography.__version__} (AESGCM, ChaCha20Poly1305, HKDF imported)")

    for module in ("preprocess", "model", "federated", "zkp", "oblivious_transfer",
                   "assignment3_experiments"):
        importlib.import_module(module)
        print(f"IMPORT OK  src/{module}.py")
    for module in ("static_checks", "test_zkp", "test_ot", "test_fl_security", "security_audit"):
        if str(ROOT / "tests") not in sys.path:
            sys.path.insert(0, str(ROOT / "tests"))
        importlib.import_module(module)
        print(f"IMPORT OK  tests/{module}.py")
    print("ALL SYNTAX AND IMPORT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
