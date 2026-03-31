# vLLM + TurboQuant on NVIDIA GB10 (Grace Blackwell)

> Build guide for vLLM 0.18.1 with TurboQuant KV cache compression on GB10 aarch64 / CUDA 13.0 / SM 12.1. Tested and confirmed working on Gigabyte AI Top Atom, March 2026.

## Results

TurboQuant delivers **10–15% faster generation** than FP8 KV cache on Qwen3-8B, with improved prefix cache hit rates:

| Metric | FP8 Baseline | TurboQuant | Delta |
|--------|-------------|------------|-------|
| Peak generation throughput | 10.8 tok/s | **11.9 tok/s** | **+10%** |
| Steady-state generation | ~9–10 tok/s | ~9.8–11.8 tok/s | **+10–15%** |
| Prefix cache hit rate | 0% | 16–19% | TQ enables reuse |

Measured on Qwen3-8B (bf16, 36 layers, 8 GQA KV heads) with `--enforce-eager` and `--gpu-memory-utilization 0.70`. Higher gains are expected without eager mode and at longer context lengths where KV cache pressure dominates.

For comparison, community benchmarks on DGX Spark show TQ3 delivering **13–21% faster decode** on GLM-4.7-Flash with `--gpu-memory-utilization 0.92` and CUDA graph compilation enabled ([source](https://forums.developer.nvidia.com/t/why-turboquant-saves-dgx-twice/364736)).

## Confirmed Stack

| Component | Version |
|-----------|---------|
| GPU | NVIDIA GB10 (SM 12.1) |
| Memory | 128 GB unified LPDDR5x |
| OS | Ubuntu 24.04 (aarch64) |
| CUDA | 13.0 |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.18.1+cu130 ([mitkox/vllm-turboquant](https://github.com/mitkox/vllm-turboquant)) |
| Triton | 3.6.0 |
| TQ Plugin | turboquant-vllm 1.2.2 (tq4_backend) |
| Build arch | `TORCH_CUDA_ARCH_LIST='12.0'` (not 12.1 — critical) |

## Quick Start (if you just want the commands)

```bash
# Baseline (FP8 KV cache)
vllm serve Qwen/Qwen3-8B --port 5000 --max-model-len 8192 \
  --gpu-memory-utilization 0.70 --trust-remote-code --enforce-eager \
  --kv-cache-dtype fp8_e4m3

# TurboQuant (TQ4 KV cache compression)
vllm serve Qwen/Qwen3-8B --port 5000 --max-model-len 8192 \
  --gpu-memory-utilization 0.70 --trust-remote-code --enforce-eager \
  --attention-backend CUSTOM

# Nemotron-3-Super-120B (modelopt, no TQ — see Known Limitations)
vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 --port 5000 \
  --max-model-len 8192 --gpu-memory-utilization 0.90 --trust-remote-code \
  --enforce-eager
```

## Why This Is Hard

The GB10 is an aarch64 ARM system with CUDA 13.0 and SM 12.1. This creates a cascade of issues:

- **No stable cu130 aarch64 vLLM releases on PyPI.** Must build from source.
- **SM 12.1 vs SM 12.0:** GB10 is SM 12.1 but must be compiled as `sm_120`. NVFP4 kernels use `e2m1x2` instructions only available on sm_120, not sm_121. The two are binary compatible at runtime.
- **PyTorch cu130 wheels get silently replaced** by CPU-only versions during dependency resolution.
- **CUDA 13 ships `libcudart.so.13`** but packages expect `libcudart.so.12`.
- **KV cache tensor reshape bug:** vLLM's V1 engine allocates KV cache buffers that don't align to page boundaries on GB10's unified memory. Requires a runtime patch (included below).
- **Unified memory:** CPU and GPU share 128 GB. Other processes (LM Studio, Ollama, Xorg) directly reduce inference memory.

## Full Installation

### Prerequisites

```bash
sudo apt-get update
sudo apt-get install -y python3-dev python3.12-dev cmake ninja-build git

# uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# HuggingFace (for gated models)
pip install huggingface-hub
huggingface-cli login
```

### Step 1: Clean Old vLLM Installs

```bash
conda env remove -n vllm -y 2>/dev/null
conda env remove -n vllm312 -y 2>/dev/null
conda run -n base pip uninstall vllm -y 2>/dev/null
rm -rf ~/.vllm
find $HOME -path "*/site-packages/vllm*" -type d 2>/dev/null
# Should return nothing
```

### Step 2: Create Virtual Environment

**Always `conda deactivate` first.** Conda shadows the venv's Python.

```bash
conda deactivate 2>/dev/null
uv venv ~/.vllm-tq --python 3.12
source ~/.vllm-tq/bin/activate
which python3  # Must show ~/.vllm-tq/bin/python3
```

> uv venvs don't include pip as a module. Use `uv pip` for everything.

### Step 3: Install PyTorch cu130

```bash
uv pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu130

python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# Expected: 2.11.0+cu130 13.0 True
```

If it shows `+cpu` or `cuda: None`, reinstall with `--reinstall`.

### Step 4: libcudart Symlink

```bash
sudo ln -sf /usr/local/cuda/lib64/libcudart.so.13 /usr/local/cuda/lib64/libcudart.so.12
```

### Step 5: Build Dependencies

```bash
uv pip install setuptools setuptools-scm ninja cmake wheel packaging
```

### Step 6: Clone and Patch

```bash
git clone https://github.com/mitkox/vllm-turboquant.git ~/vllm-tq-src
cd ~/vllm-tq-src

# Patch pyproject.toml (PEP 639 compat)
sed -i 's/^license = "Apache-2.0"/license = {text = "Apache-2.0"}/' pyproject.toml
sed -i '/^license-files/d' pyproject.toml

# Patch version detection
sed -i 's/raise RuntimeError("Unknown runtime environment")/return "0.18.1"/' setup.py
```

### Step 7: Build from Source (~25 min)

**Critical: Use `12.0` not `12.1` for TORCH_CUDA_ARCH_LIST.**

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST='12.0'
export VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=10
export TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas
export SETUPTOOLS_SCM_PRETEND_VERSION="0.18.1"

uv pip install --no-build-isolation --no-deps . 2>&1 | tee ~/vllm-tq-build.log
# Expected: vllm==0.18.1+cu130, ~23 min build time
```

> If cutlass clone fails (GitHub 500), pre-clone it:
> `git clone https://github.com/nvidia/cutlass.git .deps/cutlass-src`
> `export VLLM_CUTLASS_SRC_DIR=$PWD/.deps/cutlass-src`

### Step 8: Install Runtime Dependencies

```bash
cd ~/vllm-tq-src
uv pip install -r requirements/cuda.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match
```

**Immediately verify torch wasn't downgraded:**
```bash
python3 -c "import torch; print(torch.__version__, torch.version.cuda)"
# Must be 2.11.0+cu130 — if downgraded, reinstall:
# uv pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 --reinstall
```

### Step 9: Install TurboQuant Plugin

```bash
uv pip install turboquant-vllm
python3 -c "
import importlib.metadata
eps = [e for e in importlib.metadata.entry_points(group='vllm.general_plugins')
       if 'tq' in e.name.lower()]
print('TQ plugin:', eps[0].name if eps else 'NONE')
"
# Expected: TQ plugin: tq4_backend
```

### Step 10: Apply KV Cache Reshape Patch

GB10's unified memory allocator returns buffers that don't align to vLLM's expected page boundaries. This patch truncates or adjusts the buffer to fit:

```bash
cat > /tmp/kv_patch.py << 'PATCH'
import sys
filepath = sys.argv[1]
with open(filepath, 'r') as f:
    content = f.read()

old = """                    kv_caches[layer_name] = (
                        kv_cache_raw_tensors[layer_name]
                        .view(dtype)
                        .view(kv_cache_shape)
                        .permute(*inv_order)
                    )"""

new = """                    # GB10 unified memory fix: truncate buffer to exact shape size
                    _raw = kv_cache_raw_tensors[layer_name].view(dtype)
                    _needed = 1
                    for _s in kv_cache_shape:
                        _needed *= _s
                    if _raw.numel() > _needed:
                        _raw = _raw[:_needed]
                    elif _raw.numel() < _needed:
                        # Reduce num_blocks to fit available memory
                        _page_elements = 1
                        for _s in kv_cache_shape[1:]:
                            _page_elements *= _s
                        _fit_blocks = _raw.numel() // _page_elements
                        kv_cache_shape = (_fit_blocks,) + kv_cache_shape[1:]
                        _needed = _fit_blocks * _page_elements
                        _raw = _raw[:_needed]
                    kv_caches[layer_name] = (
                        _raw
                        .view(kv_cache_shape)
                        .permute(*inv_order)
                    )"""

if old not in content:
    print("ERROR: Could not find target code block. Patch may already be applied.")
    sys.exit(1)
content = content.replace(old, new)
with open(filepath, 'w') as f:
    f.write(content)
print("KV cache reshape patch applied successfully")
PATCH

python3 /tmp/kv_patch.py ~/.vllm-tq/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py
```

> **Why is this needed?** vLLM's V1 engine computes KV cache capacity in bytes, allocates a flat uint8 tensor, then reshapes it to `[num_blocks, 2, block_size, num_kv_heads, head_dim]`. On GB10, the CUDA allocator returns a buffer whose byte count isn't evenly divisible by the page size in elements after dtype reinterpretation. This causes a `RuntimeError: shape is invalid for input of size`. The patch adjusts the block count to match the actual allocation. Models using modelopt (like Nemotron-NVFP4) bypass this code path and don't need the patch.

### Step 11: Verify

**Run from outside the source directory:**

```bash
cd ~
python3 -c "
import vllm; print('vLLM:', vllm.__version__)
import torch; print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| avail:', torch.cuda.is_available())
import triton; print('triton:', triton.__version__)
import importlib.metadata
eps = [e for e in importlib.metadata.entry_points(group='vllm.general_plugins') if 'tq' in e.name.lower()]
print('TQ plugin:', eps[0].name if eps else 'NONE')
print('GPU:', torch.cuda.get_device_name(0), '| SM:', torch.cuda.get_device_capability(0))
"
```

Expected:
```
vLLM: 0.18.1
torch: 2.11.0+cu130 | cuda: 13.0 | avail: True
triton: 3.6.0
TQ plugin: tq4_backend
GPU: NVIDIA GB10 | SM: (12, 1)
```

## Pre-Flight: Free GPU Memory

```bash
nvidia-smi
# Kill LM Studio (~25 GB): pkill -f lmstudio && pkill -f llmster
# Kill Ollama: sudo systemctl stop ollama
```

## Serving

### Baseline (FP8)

```bash
conda deactivate 2>/dev/null
source ~/.vllm-tq/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}

vllm serve Qwen/Qwen3-8B \
  --port 5000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.70 \
  --trust-remote-code \
  --enforce-eager \
  --kv-cache-dtype fp8_e4m3
```

### TurboQuant

```bash
vllm serve Qwen/Qwen3-8B \
  --port 5000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.70 \
  --trust-remote-code \
  --enforce-eager \
  --attention-backend CUSTOM
```

### Nemotron-3-Super-120B

```bash
vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --port 5000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --enforce-eager
```

### Shell Alias

```bash
# Add to ~/.bashrc
alias vllm-tq='conda deactivate 2>/dev/null; source ~/.vllm-tq/bin/activate && \
  export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$LD_LIBRARY_PATH && \
  export FLASHINFER_JIT_CACHE_DIR=$HOME/.cache/flashinfer'
```

## Known Limitations

### TurboQuant + Nemotron-H: Incompatible

NVIDIA-Nemotron-3-Super-120B-A12B is a Mamba2-Transformer hybrid (88 layers: 40 mamba, 40 MoE, 8 attention). TurboQuant cannot be applied because:

1. **Only 8/88 layers generate KV cache** — minimal compression benefit
2. **modelopt forces `kv_cache_dtype=fp8_e4m3`** — the TQ CUSTOM backend rejects this
3. **Hybrid state management** (Mamba recurrent state + attention KV cache) isn't supported by any TQ implementation yet

Nemotron serves fine without TQ at ~13.6 tok/s peak on GB10.

### SM 12.0 vs 12.1

GB10 is SM 12.1 but must compile as SM 12.0. The NVFP4 `cvt with .e2m1x2` instructions exist on sm_120 but not sm_121. At runtime, sm_120 kernels execute correctly on sm_121 hardware (binary compatible). Using `TORCH_CUDA_ARCH_LIST='12.1'` produces kernels that crash with `CUDA error: an illegal instruction was encountered`.

### CUDA Graphs

`--enforce-eager` is required for stability. Without it, CUDA graph capture can produce `illegal instruction` errors during the second request. This costs ~20-30% throughput. The community is working on fixes.

### KV Cache Reshape Bug

Standard (non-modelopt) models crash with `RuntimeError: shape is invalid for input of size` during KV cache initialization. The patch in Step 10 fixes this. The root cause is a mismatch between how vLLM's memory profiler reports available bytes and how the reshape function interprets element counts on GB10's unified memory architecture.

### vLLM 0.18.2 Regression

vLLM 0.18.2 has the same KV cache reshape bug and additionally regressed some KV cache allocation logic. Stick with 0.18.1 (mitkox fork) for now.

## Nemotron Architecture Reference

| Property | Value |
|----------|-------|
| Total layers | 88 |
| Mamba layers | 40 |
| MoE layers | 40 |
| Attention layers | 8 (indices: 7, 16, 25, 36, 47, 58, 69, 78) |
| head_dim | 128 |
| num_kv_heads | 2 |
| Architecture | `NemotronHForCausalLM` |
| Config field | `layers_block_type` (not `layer_types`) |

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: setuptools_scm` | Conda shadowing venv | `conda deactivate` first |
| `project.license must be valid` | Old setuptools vs PEP 639 | Patch pyproject.toml (Step 6) |
| `Unknown runtime environment` | Version detection fails | Patch setup.py (Step 6) |
| `Unsupported platform` / `torch.version.cuda is None` | CPU-only torch installed | Reinstall cu130 torch |
| `torch downgraded after deps install` | uv replaced cu130 with CPU | `--no-deps` for build; reinstall torch |
| `undefined symbol: _ZN3c1013MessageLogger` | ABI mismatch (torch version changed) | Reinstall matching torch |
| `cvt with .e2m1x2 not supported on sm_121` | Built with 12.1 instead of 12.0 | `TORCH_CUDA_ARCH_LIST='12.0'` |
| `CUDA error: illegal instruction` at runtime | sm_121 kernels or CUDA graph issue | Rebuild with sm_120 + `--enforce-eager` |
| `shape is invalid for input of size` | KV cache reshape bug on GB10 | Apply patch (Step 10) |
| `Free memory less than desired` | Other processes using unified memory | Kill LM Studio/Ollama |
| `No module named 'vllm._C'` | Running from source directory | `cd ~` first |
| `No module named pip` | uv venv lacks pip | Use `uv pip` |
| `setuptools>=77 not found` | cu130 index has old version | `--index-strategy unsafe-best-match` |
| `kv_cache_dtype not supported` (CUSTOM backend) | modelopt forces fp8 | TQ incompatible with modelopt models |
| `GitHub 500 during cutlass clone` | Transient GitHub error | Pre-clone cutlass manually |

## References

- [TurboQuant paper (arXiv:2504.19874)](https://arxiv.org/abs/2504.19874) — ICLR 2026
- [Google Research blog](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- [mitkox/vllm-turboquant](https://github.com/mitkox/vllm-turboquant) — vLLM 0.18.1 fork (base for this build)
- [Alberto-Codes/turboquant-vllm](https://github.com/Alberto-Codes/turboquant-vllm) — pip plugin (tq4_backend)
- [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) — llama.cpp integration
- [0xSero/turboquant](https://github.com/0xSero/turboquant) — Triton kernels + vLLM adapter
- [NVIDIA Forums: "Why TurboQuant saves DGX twice"](https://forums.developer.nvidia.com/t/why-turboquant-saves-dgx-twice/364736) — GB10 benchmarks
- [vLLM PR #38280](https://github.com/vllm-project/vllm/pull/38280) — Upstream TQ (WIP)
- [natolambert/dgx-spark-setup](https://github.com/natolambert/dgx-spark-setup) — GB10 ML setup guide
- [stablehigashi GB10 guide](https://gist.github.com/stahiga/afee2bb27c58d4526e23bd0ca90f76d7) — KV cache bug documentation
- [scrya-com/rotorquant](https://github.com/scrya-com/rotorquant) — Clifford algebra alternative

---

*Built and tested on Singularity (Gigabyte AI Top Atom, GB10, 128 GB) — March 31, 2026*
