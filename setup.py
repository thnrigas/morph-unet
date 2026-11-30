#
# Optional ahead-of-time build script for the fused morphological CUDA extension (`_morph_cuda`).
#
# Note: `networks/morph_cuda.py` ALREADY JIT-compiles and caches `_morph_cuda` automatically on the
# first CUDA forward pass. Run this script if you want to pre-compile ahead of time on a GPU VM:
#
#   python3 setup.py build_ext --inplace
#   # or:
#   pip install -e . --no-build-isolation
#

import os
import shutil
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

if CUDA_HOME is None and os.path.isfile("/usr/local/cuda/bin/nvcc"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")

ext_modules = []
if CUDA_HOME is not None or shutil.which("nvcc") is not None:
    ext_modules.append(
        CUDAExtension(
            name="_morph_cuda",
            sources=[
                "networks/csrc/morph_cuda.cpp",
                "networks/csrc/morph_cuda_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],          # no -std: torch adds the standard it needs (C++20 for 2.14)
                "nvcc": ["-O3", "--expt-relaxed-constexpr"],
            },
        )
    )

setup(
    name="morph-unet-cuda",
    version="0.1.0",
    description="Fused CUDA kernels for trainable soft-morphological U-Net layers",
    ext_modules=ext_modules,
    cmdclass={
        "build_ext": BuildExtension.with_options(use_ninja=shutil.which("ninja") is not None)
    },
)
