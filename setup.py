"""setup.py for the HexCore Python package, published on PyPI as
"hl-hexcore" (NOT bare "hexcore" -- that name is already taken by an
unrelated project; see PACKAGING.md). Install with:

    pip install hl-hexcore

("hexcore-llm" was a short-lived alias project carrying the same code;
it is legacy. "hl-hexcore" is canonical because every install command
in the docs, the Kaggle card and the quickstart notebook uses it.)

...and it's used in code exactly the same either way:

    import hexcore
    from hexcore.host import PagedKVCache

Two extension modules, built under different conditions:

  hexcore.host._hexcore_host  -- pybind11, pure C++20, no CUDA needed.
                                  ALWAYS built. This is what was actually
                                  compiled, installed via `pip install .`,
                                  and tested end-to-end in the session
                                  that wrote this package -- see
                                  tests/python/ (13/13 passing) and
                                  PACKAGING.md for the exact commands run.

  hexcore.cuda._hexcore_cuda   -- torch C++/CUDA extension. Only built
                                  when `torch` is importable AND
                                  torch.cuda.is_available() is True (or
                                  when --with-cuda is forced). This
                                  extension's source
                                  (hexcore/cuda/torch_ext.cpp) has NOT
                                  been compiled or run anywhere yet --
                                  there was no CUDA toolkit/GPU in the
                                  environment that wrote it. Build and
                                  smoke-test it yourself per
                                  hexcore/cuda/BUILD_AND_TEST.md before
                                  trusting it.

IMPORTANT STRUCTURAL NOTE: this file lives at the REPO ROOT (not in a
`python/` subdirectory) specifically so that `include/` and `src/` are
proper siblings reachable by a relative path. An earlier version of
this package had setup.py inside `python/` and reached out via
`../include` -- which works for a local development build (the whole
repo is on disk) but breaks for a real PyPI sdist install, where only
the files this setup.py's packaging config declares (via MANIFEST.in)
get shipped, and `../include` would point outside the extracted
package entirely. See PACKAGING.md for the full explanation and the
local build+install test that verifies this restructuring actually
works.
"""
import os
import sys

from setuptools import find_packages, setup

import pybind11

HERE = os.path.dirname(os.path.abspath(__file__))
INCLUDE_DIR = os.path.join(HERE, "include")

with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    LONG_DESCRIPTION = f.read()

ext_modules = []

# --- always-built host extension (no CUDA dependency) ---
from pybind11.setup_helpers import Pybind11Extension, build_ext  # noqa: E402

ext_modules.append(
    Pybind11Extension(
        "hexcore.host._hexcore_host",
        sources=["hexcore/host/bindings.cpp"],
        include_dirs=[INCLUDE_DIR, pybind11.get_include()],
        cxx_std=20,
    )
)

cmdclass = {"build_ext": build_ext}

# --- optional CUDA extension, only if torch+CUDA is present ---
want_cuda = "--with-cuda" in sys.argv or os.environ.get("HEXCORE_BUILD_CUDA") == "1"
if want_cuda:
    sys.argv = [a for a in sys.argv if a != "--with-cuda"]
    try:
        import torch
        from torch.utils.cpp_extension import CUDAExtension, BuildExtension

        if not torch.cuda.is_available():
            print("WARNING: --with-cuda requested but torch.cuda.is_available() "
                  "is False. Skipping hexcore.cuda extension.", file=sys.stderr)
        else:
            # paged_attention_kernel.cu calls the CUDA DRIVER API (cuTensorMapEncodeTiled), which
            # lives in libcuda, not libcudart -- so the extension must link libcuda or importing it
            # fails with "undefined symbol: cuTensorMapEncodeTiled" (observed on a Colab T4). The
            # toolkit's stub libcuda is used at link time; the real driver library is found at run time.
            from torch.utils.cpp_extension import CUDA_HOME
            stub_dirs = [d for d in (
                os.path.join(CUDA_HOME or "", "lib64", "stubs"),
                os.path.join(CUDA_HOME or "", "targets", "x86_64-linux", "lib", "stubs"),
                "/usr/local/cuda/lib64/stubs",
            ) if os.path.isdir(d)]
            libcuda_dirs = list(stub_dirs)
            if not any(os.path.isfile(os.path.join(d, "libcuda.so")) for d in stub_dirs):
                # Minimal / CUDA-13 images can ship stub directories without the
                # unversioned libcuda.so (the driver only provides libcuda.so.1).
                # Symlink the driver library into a private link dir so -lcuda
                # resolves at link time; the real driver is loaded at run time.
                import glob as _glob
                import tempfile
                link_dir = os.path.join(tempfile.gettempdir(), "hexcore-libcuda")
                os.makedirs(link_dir, exist_ok=True)
                cands = []
                for pat in ("/usr/lib/**/libcuda.so*", "/lib/**/libcuda.so*",
                            "/usr/local/**/libcuda.so*"):
                    cands += _glob.glob(pat, recursive=True)
                for cand in cands:
                    if ".so" not in os.path.basename(cand) or not os.path.isfile(cand):
                        continue  # skip .a / broken symlinks
                    dst = os.path.join(link_dir, "libcuda.so")
                    if not os.path.lexists(dst):
                        os.symlink(cand, dst)
                    libcuda_dirs.append(link_dir)
                    break
            ext_modules.append(
                CUDAExtension(
                    name="hexcore.cuda._hexcore_cuda",
                    sources=[
                        "hexcore/cuda/torch_ext.cpp",
                        os.path.join(HERE, "src/cuda/paged_attention_kernel.cu"),
                        os.path.join(HERE, "src/cuda/quant_layout.cu"),
                    ],
                    include_dirs=[INCLUDE_DIR],
                    libraries=["cuda"],
                    library_dirs=libcuda_dirs,
                )
            )
            cmdclass["build_ext"] = BuildExtension
    except ImportError:
        print("WARNING: --with-cuda requested but torch is not importable. "
              "Skipping hexcore.cuda extension.", file=sys.stderr)

setup(
    name="hl-hexcore",
    # NOTE: the PyPI DISTRIBUTION name ("hexcore-llm", what you type after
    # `pip install`) is deliberately different from the importable module
    # name ("hexcore", what you type after `import`) -- this is a normal,
    # well-established pattern (e.g. `pip install beautifulsoup4` gives you
    # `import bs4`). It's necessary here because "hexcore" is ALREADY
    # REGISTERED on PyPI by an unrelated project (a Spanish-language
    # hexagonal-architecture/DDD web framework, nothing to do with LLM
    # inference) -- verified by querying https://pypi.org/pypi/hexcore/json
    # during this session, which returned an existing, unrelated package.
    # Publishing under the bare name "hexcore" is not possible; see
    # PACKAGING.md for the full naming investigation and other available
    # alternatives that were checked.
    version="1.0.0",
    description="Paged, quantized KV-cache attention allocator and kernels for LLM inference",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="Rasuljanov Muhammadali",
    license="Apache-2.0",
    url="https://github.com/REPLACE-ME/hexcore",  # placeholder -- see PACKAGING.md
    project_urls={
        "Bug Tracker": "https://github.com/REPLACE-ME/hexcore/issues",
        "Source": "https://github.com/REPLACE-ME/hexcore",
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: C++",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries",
    ],
    keywords=["llm", "inference", "kv-cache", "cuda", "attention", "quantization"],
    packages=find_packages(exclude=["tests", "tests.*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.9",
    install_requires=["pybind11>=2.11"],
    extras_require={
        "cuda": ["torch>=2.0"],
        "dev": ["pytest>=7.0"],
    },
    zip_safe=False,
)
