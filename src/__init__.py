"""Dog Emotion Classification — PyTorch package."""

import os
from pathlib import Path

# Prevent OpenBLAS/OMP thread pools from over-allocating virtual memory on Windows.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Keep all project caches, downloads, and temporary files strictly on the project drive (D:).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE_ROOT = _PROJECT_ROOT / ".cache"
_TMP_ROOT = _PROJECT_ROOT / ".tmp"

_DIR_ENV_MAP = {
    "XDG_CACHE_HOME": _CACHE_ROOT,
    "TORCH_HOME": _CACHE_ROOT / "torch",
    "TORCHINDUCTOR_CACHE_DIR": _CACHE_ROOT / "torchinductor",
    "TRITON_CACHE_DIR": _CACHE_ROOT / "triton",
    "CUDA_CACHE_PATH": _CACHE_ROOT / "cuda",
    "HF_HOME": _CACHE_ROOT / "huggingface",
    "MPLCONFIGDIR": _CACHE_ROOT / "matplotlib",
    "PIP_CACHE_DIR": _CACHE_ROOT / "pip",
    "TEMP": _TMP_ROOT,
    "TMP": _TMP_ROOT,
    "TMPDIR": _TMP_ROOT,
}

for _var, _path in _DIR_ENV_MAP.items():
    _path.mkdir(parents=True, exist_ok=True)
    os.environ[_var] = str(_path)

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
