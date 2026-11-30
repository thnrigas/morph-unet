#
# Shared pytest setup for the fused morphological CUDA kernels (networks/morph_cuda.py + networks/csrc/).
#
#   python -m pytest tests -m "not slow"          # correctness: parity, gradcheck, edge cases, whole models
#   python -m pytest tests -m slow -s             # short A/B training runs (minutes per model)
#   python -u tests/bench.py                      # speed / memory benchmark (a script, not a test)
#
# Every kernel test needs a CUDA GPU; without one they are skipped, and a failed extension build is an error.
#
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from networks import morph_cuda  # noqa: E402


def pytest_report_header(config):
    if not torch.cuda.is_available():
        return f"torch {torch.__version__} | no CUDA GPU: the kernel tests will be skipped"
    return f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}"


@pytest.fixture(scope="session")
def dev():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if morph_cuda._load_ext() is None:
        pytest.fail("the _morph_cuda extension failed to build/load "
                    "(see the compiler errors with: python networks/morph_cuda.py --verbose)")
    return torch.device("cuda")


@pytest.fixture(autouse=True)
def _exact_fp32():
    """fp32 means fp32 on both sides: TF32 off for matmuls AND convolutions. The L4/A100 default to TF32, which
    amplifies tiny rounding differences through whole networks (that was the L4 'masked StrictMorph' failure).
    All cuDNN/TF32 flags are restored after each test."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
     torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = saved
