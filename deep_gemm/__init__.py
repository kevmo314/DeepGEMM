import atexit
import os
import torch

# Set some default environment provided at setup
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass

# The JIT finds nvcc through CUDA_HOME, and cache keys hash its version: default to the
# nvidia-cuda-nvcc wheel, which the precompiled kernels below were compiled with
if 'CUDA_HOME' not in os.environ and 'CUDA_PATH' not in os.environ:
    import importlib.metadata
    try:
        _nvcc = next((f for f in importlib.metadata.files('nvidia-cuda-nvcc') or () if f.name == 'nvcc'), None)
        if _nvcc is not None:
            os.environ['CUDA_HOME'] = str(_nvcc.locate().resolve().parent.parent)
    except importlib.metadata.PackageNotFoundError:
        pass

# Kernels precompiled into the wheel: a read-only JIT cache root after the writable one
_precompiled = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'precompiled')
if os.path.isdir(os.path.join(_precompiled, 'cache')):
    _roots = os.environ.get('DG_JIT_CACHE_DIR') or os.path.join(os.path.expanduser('~'), '.dj')
    if _precompiled not in _roots.split(':'):
        os.environ['DG_JIT_CACHE_DIR'] = f'{_roots}:{_precompiled}'

    # DG_JIT_PRECOMPILED_ONLY=1 runs on the cached kernels alone, with no nvcc: one that is
    # missing raises instead of compiling. Without nvcc to ask, the JIT takes the compiler
    # version in their cache keys from DG_JIT_COMPILER_VERSION: the one these record
    if 'DG_JIT_COMPILER_VERSION' not in os.environ:
        import json
        with os.scandir(os.path.join(_precompiled, 'cache')) as _entries:
            _entry = next(_entries, None)
        if _entry is not None:
            with open(os.path.join(_entry.path, 'meta.json')) as _meta:
                os.environ['DG_JIT_COMPILER_VERSION'] = json.load(_meta)['compiler_info']['version']

# Configs
from . import _C
from ._C import (
    shutdown,
    set_num_sms,
    get_num_sms,
    set_tc_util,
    get_tc_util,
    set_ignore_compile_dims,
    set_block_size_multiple_of,
    set_pdl,
    get_pdl,
    use_deterministic_algorithms,
)

# cuBLASLt Kernels
from ._C import (
    cublaslt_gemm_nt, cublaslt_gemm_nn,
    cublaslt_gemm_tn, cublaslt_gemm_tt,
    cublaslt_nvfp4_gemm_nt,
    batched_syrk, batched_symm,
)

# DeepGEMM Kernels
from ._C import (
    # FP8-FP4 GEMMs (accept any FP8/FP4 operand combination)
    fp8_fp4_gemm_nt, fp8_fp4_gemm_nn,
    fp8_fp4_gemm_tn, fp8_fp4_gemm_tt,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_fp4_gemm_nn_contiguous,
    m_grouped_fp8_fp4_gemm_nt_masked,
    # FP8/FP4 GEMMs (alias)
    fp4_gemm_nt,
    fp8_gemm_nt, fp8_gemm_nn,
    fp8_gemm_tn, fp8_gemm_tt,
    # FP8 gate/up GEMM written as the SwiGLU's FP8 activation
    fp8_gemm_nt_swiglu,
    m_grouped_fp8_gemm_nt_contiguous_swiglu,
    # Ahead-of-time compilation (no GPU needed)
    precompile_fp8_gemm_nt,
    precompile_fp8_gemm_nt_swiglu,
    precompile_m_grouped_fp8_gemm_nt_contiguous_swiglu,
    precompile_m_grouped_fp8_gemm_nt_contiguous,
    precompile_m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_fp4_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nn_contiguous,
    m_grouped_fp4_gemm_nt_masked,
    m_grouped_fp8_gemm_nt_masked,
    k_grouped_fp4_gemm_nt_contiguous,
    k_grouped_fp8_gemm_nt_contiguous,
    k_grouped_fp8_gemm_tn_contiguous,
    # BF16 GEMMs
    bf16_gemm_nt, bf16_gemm_nn,
    bf16_gemm_tn, bf16_gemm_tt,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    m_grouped_bf16_gemm_nt_masked,
    k_grouped_bf16_gemm_tn_contiguous,
    # MegaGate kernels
    bf16_mega_gate,
    # Einsum kernels
    einsum,
    fp8_einsum,
    # Attention kernels
    get_mqa_logits_metadata,
    fp8_fp4_mqa_logits,
    get_paged_mqa_logits_metadata,
    fp8_fp4_paged_mqa_logits,
    get_sparse_mqa_logits_metadata,
    get_paged_sparse_mqa_logits_metadata,
    fp8_fp4_sparse_mqa_logits,
    fp8_fp4_paged_sparse_mqa_logits,
    # Hyperconnection kernels
    mega_mhc,
    tf32_hc_prenorm_gemm,
    # Layout kernels
    transform_sf_into_required_layout,
    # MegaMoE
    get_block_m_for_mega_moe_inference,
)

# Mega kernels
from .mega_moe import (
    SymmetricBuffer,
    MegaMoEInferenceSymmetricBuffer,
    get_symm_buffer_for_mega_moe_inference,
    transform_weights_for_mega_moe_inference,
    fp8_fp4_mega_moe_inference,
    bf16_mega_moe_inference,
)
from .mega_moe.compat import *

# Epilogue classes
from ._C import epilogue

# Locality domain helpers
from . import locality_domain
from .locality_domain import (
    get_num_locality_domains,
    is_localization_available,
    localize,
    is_localized,
    destroy_localizer,
)

# Some utils
from . import testing
from . import utils
from .utils import *

# Experimental kernels
from ._C import experimental

# Legacy Triton kernels for A100
try:
    from . import legacy
except Exception as e:
    print(f'Failed to load legacy DeepGEMM A100 Triton kernels: {e}')

# Initialize CPP modules
_C.init(os.path.dirname(os.path.abspath(__file__)))
# Native cuBLASLt exit callbacks can free handle storage before C++ static destructors.
# Release handles and workspaces while Python, PyTorch and CUDA are still available.
atexit.register(shutdown)

__version__ = '2.9.4'
