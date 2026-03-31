# vLLM + TurboQuant on NVIDIA GB10 (Grace Blackwell)

**Build guide for vLLM 0.18.1 with TurboQuant KV cache compression on GB10 aarch64 / CUDA 13.0 / SM 12.1**

Getting vLLM with TurboQuant running on the GB10 Grace Blackwell superchip is not a straightforward `pip install`. The aarch64 + CUDA 13.0 + SM 12.1 combination sits at the bleeding edge of the ecosystem, and nearly every step has a compatibility gotcha. This guide documents the exact sequence that works, including every pitfall encountered along the way.

---

## Hardware & Software

| Component | Detail |
|-----------|--------|
| Platform | Gigabyte AI Top Atom (GB10 Grace Blackwell Superchip) |
| Memory | 128 GB unified LPDDR5x |
| GPU | Blackwell, SM 12.1 (CUDA Capability 12.1) |
| CUDA | 13.0 |
| OS | Ubuntu 24.04 (aarch64) |
| Python | 3.12.3 |
| Target model | Nemotron-3-Super-120B-A12B-NVFP4 (~70 GB weights) |

---

## What is TurboQuant?

TurboQuant (Google Research, ICLR 2026) is a training-free KV cache compression algorithm that quantizes key-value vectors to 3-4 bits per coordinate with near-zero quality loss. It uses a two-stage pipeline: **PolarQuant** (random orthogonal rotation + Lloyd-Max scalar quantization) followed by **QJL** residual correction. No calibration, no codebooks, no model-specific tuning.

On GB10 hardware (DGX Spark benchmarks by forum user `flash3`), TQ3 delivers 13-21% faster decode than FP8 KV cache with identical accuracy:

| KV Cache | Short (20t) | Medium (150t) | Long (400t) | Math Accuracy |
|----------|-------------|----------------|-------------|---------------|
| FP8 | 37.2 tok/s | 40.7 tok/s | 40.3 tok/s | 100% |
| TQ3 | 45.2 tok/s (+22%) | 47.2 tok/s (+16%) | 42.8 tok/s (+6%) | 100% |
| TQ4 | 40.6 tok/s (+9%) | 42.5 tok/s (+5%) | 45.9 tok/s (+14%) | 100% |

For unified LPDDR5x memory where every GB counts twice (capacity *and* bandwidth), TQ3 drops a 128K-context 32B session from ~30 GB KV cache to ~6 GB.

---

## Why This Is Hard

The GB10 is an aarch64 ARM system with CUDA 13.0 and SM 12.1. This creates a cascade of compatibility issues:

- No stable cu130 aarch64 vLLM releases exist on PyPI. You must build from source.
- PyTorch cu130 aarch64 wheels exist but are easily overwritten by CPU-only versions during dependency resolution.
- CUDA 13 ships `libcudart.so.13` but many packages expect `libcudart.so.12`. A symlink is required.
- SM 12.1 triggers PyTorch warnings about unsupported capability -- these are harmless (sm_120 kernels are binary compatible with sm_121).
- The TurboQuant vLLM fork uses modern `pyproject.toml` fields that older setuptools versions reject.

---

## Prerequisites

```bash
# Build essentials
sudo apt-get update
sudo apt-get install -y python3-dev python3.12-dev cmake ninja-build git

# uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

---

## Step 1: Clean Up Old vLLM Installs

If you have any existing vLLM installations, remove them first. Zombie installs cause PATH conflicts.

```bash
# Remove conda vllm environments
conda env remove -n vllm -y 2>/dev/null
conda env remove -n vllm312 -y 2>/dev/null

# Remove vllm from conda base
conda run -n base pip uninstall vllm -y 2>/dev/null

# Remove any standalone venv
rm -rf ~/.vllm

# Verify nothing remains
find $HOME -path "*/site-packages/vllm*" -type d 2>/dev/null
# Should return nothing
```

---

## Step 2: Create the Virtual Environment

**Critical:** Always `conda deactivate` first. If conda's base env is active, it shadows the venv's Python/pip, causing builds to use the wrong interpreter.

```bash
conda deactivate 2>/dev/null

uv venv ~/.vllm-tq --python 3.12
source ~/.vllm-tq/bin/activate

# Verify
which python3
# Must show: /home/<user>/.vllm-tq/bin/python3
```

---

## Step 3: Install PyTorch with CUDA 13.0

```bash
uv pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu130

# If cu130 stable doesn't have aarch64 wheels, use nightly:
# uv pip install --pre torch torchvision torchaudio \
#   --index-url https://download.pytorch.org/whl/nightly/cu130

# Verify CUDA support
python3 -c "import torch; print('version:', torch.__version__); print('cuda:', torch.version.cuda); print('avail:', torch.cuda.is_available())"
# Expected: version: 2.11.0+cu130 | cuda: 13.0 | avail: True
```

If `avail: False`: You likely have a CPU-only wheel. Uninstall and reinstall with `--reinstall` flag.

> **Warning:** The SM 12.1 warning (`Found GPU0 NVIDIA GB10 which is of cuda capability 12.1...`) is safe to ignore. SM 12.0 and 12.1 are binary compatible. Confirmed by PyTorch maintainers.

---

## Step 4: Fix libcudart Symlink

vLLM and many CUDA packages link against `libcudart.so.12`, which doesn't exist on CUDA 13.0 systems.

```bash
sudo ln -sf /usr/local/cuda/lib64/libcudart.so.13 /usr/local/cuda/lib64/libcudart.so.12
```

---

## Step 5: Install Build Dependencies

```bash
uv pip install setuptools setuptools-scm ninja cmake wheel packaging
```

---

## Step 6: Clone the TurboQuant vLLM Fork

We use mitkox/vllm-turboquant (vLLM 0.18.1rc1 with TurboQuant integrated). Full clone -- do not use `--depth 1` (shallow clones break version detection).

```bash
git clone https://github.com/mitkox/vllm-turboquant.git ~/vllm-tq-src
cd ~/vllm-tq-src
```

---

## Step 7: Patch pyproject.toml

The fork's `pyproject.toml` uses PEP 639 license format which requires setuptools 75+. The version in the venv is older, so we patch it:

```bash
# Fix license field format
sed -i 's/^license = "Apache-2.0"/license = {text = "Apache-2.0"}/' pyproject.toml

# Remove license-files (also requires newer setuptools)
sed -i '/^license-files/d' pyproject.toml

# Verify
grep '^license' pyproject.toml
# Should show: license = {text = "Apache-2.0"}
```

---

## Step 8: Patch setup.py Version Detection

The fork's `get_vllm_version()` function doesn't recognize the GB10 runtime environment. Hardcode the version:

```bash
sed -i 's/raise RuntimeError("Unknown runtime environment")/return "0.18.1"/' setup.py

# Verify
grep -n 'return "0.18.1"' setup.py
```

---

## Step 9: Build vLLM from Source

Two critical flags:

- `--no-build-isolation` -- Uses the venv's torch (with CUDA) instead of creating a temp build env without it.
- `--no-deps` -- Prevents uv from resolving dependencies and replacing your cu130 torch with a CPU-only version.

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST='12.1'
export VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=10
export TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas
export VLLM_USE_FLASHINFER_MXFP4_MOE=1
export SETUPTOOLS_SCM_PRETEND_VERSION="0.18.1"

uv pip install --no-build-isolation --no-deps . 2>&1 | tee ~/vllm-tq-build.log
```

Build takes approximately 30 minutes on GB10's 20 ARM cores.

---

## Step 10: Install Runtime Dependencies

After the build completes, install vLLM's remaining dependencies without touching torch:

```bash
uv pip install -r requirements/cuda.txt \
  --index-url https://download.pytorch.org/whl/cu130
```

If this overwrites torch, reinstall it:

```bash
uv pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu130 --reinstall
```

---

## Step 11: Install TurboQuant Plugin (Optional Fallback)

The `turboquant-vllm` plugin provides an alternative integration path via vLLM's entry point system:

```bash
uv pip install turboquant-vllm
```

---

## Step 12: Verify

```bash
python3 -c "import vllm; print('vLLM:', vllm.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())"

# Check TurboQuant availability
python3 -c "
try:
    from vllm.model_executor.layers.quantization.turboquant import TurboQuantConfig
    print('TurboQuant: built-in ✓')
except ImportError:
    print('TurboQuant: not found in vllm (will use plugin)')
"
```

---

## Serving with TurboQuant

```bash
# Activate the environment
conda deactivate 2>/dev/null
source ~/.vllm-tq/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}
export FLASHINFER_JIT_CACHE_DIR=$HOME/.cache/flashinfer

# Option A: Built-in TurboQuant
vllm serve nvidia/Nemotron-3-Super-120B-A12B-NVFP4 \
  --kv-cache-dtype turboquant \
  --port 5000 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.92

# Option B: Plugin path
vllm serve nvidia/Nemotron-3-Super-120B-A12B-NVFP4 \
  --attention-backend CUSTOM \
  --port 5000 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.92
```

---

## Shell Alias

Add to `~/.bashrc` for easy activation:

```bash
alias vllm-tq='conda deactivate 2>/dev/null; source ~/.vllm-tq/bin/activate && \
  export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$LD_LIBRARY_PATH && \
  export FLASHINFER_JIT_CACHE_DIR=$HOME/.cache/flashinfer'
```

---

## Memory Math

For Nemotron-3-Super-120B-A12B-NVFP4 on a 128 GB GB10:

| Component | FP8 KV Cache | TQ3 KV Cache |
|-----------|-------------|-------------|
| Model weights (NVFP4) | ~70 GB | ~70 GB |
| KV cache at 65K context | ~25-30 GB | ~5-6 GB |
| Overhead (runtime, activations) | ~10 GB | ~10 GB |
| **Total** | **~105-110 GB** | **~85-86 GB** |
| **Headroom** | **~18-23 GB** | **~42-43 GB** |

TQ3 frees approximately 25 GB of headroom, enough to push context length significantly beyond 65K or serve concurrent requests.

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: setuptools_scm` | Conda base env shadowing venv | `conda deactivate` before `source .vllm-tq/bin/activate` |
| `project.license must be valid` | Old setuptools vs PEP 639 | `sed -i` patch on `pyproject.toml` (Step 7) |
| `project must not contain license-files` | Same setuptools incompatibility | Delete `license-files` line (Step 7) |
| `Unknown runtime environment` | `get_vllm_version()` doesn't recognize GB10 | Hardcode version return in `setup.py` (Step 8) |
| `Unsupported platform` | `torch.version.cuda` returns `None` | CPU-only torch was installed; reinstall cu130 wheel |
| `libcudart.so.12: No such file` | CUDA 13 only ships `libcudart.so.13` | Create symlink (Step 4) |
| `SM 12.1 > max supported 12.0` warning | PyTorch build doesn't list sm_121 | Harmless; sm_120/121 are binary compatible |
| torch replaced with CPU-only during build | uv dependency resolution | Use `--no-deps` flag, reinstall cu130 torch after |

---

## References

- [TurboQuant paper (arXiv:2504.19874)](https://arxiv.org/abs/2504.19874)
- [Google Research blog post](https://research.google/blog/)
- [mitkox/vllm-turboquant](https://github.com/mitkox/vllm-turboquant) -- vLLM 0.18.1rc1 fork with TurboQuant
- [Alberto-Codes/turboquant-vllm](https://github.com/Alberto-Codes/turboquant-vllm) -- pip-installable vLLM plugin
- [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) -- llama.cpp integration with Sparse V
- NVIDIA Forums: "Why TurboQuant saves DGX twice" -- GB10 benchmarks
- [vLLM upstream PR #38280](https://github.com/vllm-project/vllm/pull/38280) -- Official TurboQuant integration (WIP)
- [natolambert/dgx-spark-setup](https://github.com/natolambert/dgx-spark-setup) -- General GB10 ML setup guide

---

## Community Notes

- **QJL (Stage 2) may hurt attention quality.** Six independent teams confirmed that MSE-only (Stage 1 alone) performs better for KV cache due to softmax amplifying QJL variance. If you see quality issues, look for a flag to disable QJL.
- **TQ3 vs TQ4 tradeoff:** TQ3 gives the biggest short-context speedup (+22%), while TQ4 wins at longer contexts (+14%). Test both for your workload.
- **Asymmetric K/V:** For models with low-bit weight quantization (Q4_K_M), using `q8_0` for keys and `turbo4` for values can rescue quality. Keys control attention routing via softmax and are more precision-sensitive.

---

*Built on Singularity (Gigabyte AI Top Atom, GB10, 128 GB unified memory) -- March 2026*
