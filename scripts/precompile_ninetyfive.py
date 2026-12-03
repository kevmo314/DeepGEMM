"""Compiles every kernel ninetyfive's models and tests launch on Hopper into DG_JIT_CACHE_DIR,
without a GPU: the read-only cache the ninetyfive wheels carry
(.github/workflows/ninetyfive-wheels.yml).

    python precompile_ninetyfive.py [processes]

ninetyfive gives DeepGEMM
- FP8 Linears from 17 rows (fp8_gemm_nt), and an MLP's gate/up with its SwiGLU
  (fp8_gemm_nt_swiglu);
- a mixture of experts: FP8 ones (m_grouped_fp8_gemm_nt_contiguous and its _swiglu), and BF16
  and NVFP4 ones, the latter expanded to BF16 (m_grouped_bf16_gemm_nt_contiguous).
BF16 and NVFP4 Linears never reach it. So a model's FP8 variant needs its Linears' kernels, and
all three variants of a mixture-of-experts model its experts'.

A kernel follows from the weight's shape, the GPU's SM count and the tiles the heuristics pick
for the rows, so every row count is asked for: each is a compile or a cache hit.
"""

import multiprocessing
import os
import sys
import time

import deep_gemm

# H100 SXM, H200 and GH200; H100 PCIe.
NUM_SMS = (132, 114)
# Every FP8 kernel with and without uniform_k_scales (scales constant along K).
UNIFORM_K_SCALES = (False, True)
# Most rows of one fp8_gemm_nt call: ninetyfive slices longer inputs.
MAX_ROWS = 8192
# Most rows per expert, on average, of one grouped GEMM (its expected_m_for_psum_layout).
MAX_ROWS_PER_EXPERT = 8192

# The FP8 Linears ninetyfive runs with FP8 activations, by model, from its config.json:
#   (H, I, rows of the projections reading the hidden state, widths of those writing it)
# for a hidden size H and an MLP of width I: qkv_proj and the linear attention's in_proj_qkvz
# [rows, H], o_proj and out_proj [H, width], gate_up_proj [2I, H] and down_proj [H, I].
# Qwen2.5-Coder-0.5B's (H = 896) are not whole 512-column blocks: they stay off DeepGEMM.
LINEARS = {
    "Qwen3.5-0.8B": (1024, 3584, (5120, 8192), (2048,)),
    "Qwen3.5-2B": (2048, 6144, (5120, 8192), (2048,)),
    "Qwen3.5-4B": (2560, 9216, (10240, 12288), (4096,)),
    "Qwen3.5-9B": (4096, 12288, (10240, 12288), (4096,)),
    "Qwen3.5-27B, Qwen3.8-27B": (5120, 17408, (14336, 16384), (6144,)),
    # Mixtures of experts: the MLP is the shared expert. Qwen3.8-Flash-Next (Qwen4) keeps
    # its attention and shared expert in BF16.
    "Qwen3.5-35B-A3B": (2048, 512, (9216, 12288), (4096,)),
    "Qwen3.5-122B-A10B": (3072, 1024, (17408, 20480), (8192,)),
    "Qwen3.5-397B-A17B": (4096, 1024, (17408, 20480), (8192,)),
    "Qwen2.5-Coder-1.5B": (1536, 8960, (2048,), (1536,)),
    "Qwen2.5-Coder-3B": (2048, 11008, (2560,), (2048,)),
    "Qwen2.5-Coder-7B": (3584, 18944, (4608,), (3584,)),
    "Qwen2.5-Coder-14B": (5120, 13824, (7168,), (5120,)),
    "Qwen2.5-Coder-32B": (5120, 27648, (7168,), (5120,)),
    "Qwen3-0.6B, Qwen3-ASR-0.6B": (1024, 3072, (4096,), (2048,)),
    "Qwen3-1.7B, Qwen3-ASR-1.7B": (2048, 6144, (4096,), (2048,)),
    "Qwen3-4B": (2560, 9728, (6144,), (4096,)),
    "Qwen3-8B": (4096, 12288, (6144,), (4096,)),
    "Qwen3-14B": (5120, 17408, (7168,), (5120,)),
    "Qwen3-32B": (5120, 25600, (10240,), (8192,)),
}

# Mixtures of experts: (experts E, H, I) of gate/up [E, 2I, H] and down [E, H, I] weights.
EXPERTS = {
    "Qwen3.5-35B-A3B": (256, 2048, 512),
    "Qwen3.5-122B-A10B": (256, 3072, 1024),
    "Qwen3.5-397B-A17B": (512, 4096, 1024),
    "Qwen3.8-Flash-Next": (512, 2560, 640),
}

# ninetyfive's tests run under DG_JIT_PRECOMPILED_ONLY, so the kernels of their toy models and
# bare weights ship too: every shape its CI's record of them names, for the GH200 they run on
# and without uniform_k_scales, which no test passes. A test that launches another fails
# naming the kernel: add its shape here.
TEST_SMS = (132,)
# [N, K] of the tests' FP8 Linears, and of the gate/up weights they run with a fused SwiGLU.
TEST_LINEARS = (
    (128, 512), (256, 512), (512, 512), (512, 1024), (768, 512),
    (1024, 512), (1024, 1024), (1024, 5120), (1536, 512), (2048, 1024),
)
TEST_SWIGLUS = ((512, 512), (512, 1024), (1024, 512), (1024, 1024), (2048, 512), (2048, 1024))
# (experts E, H, I) of the tests' mixtures of experts.
TEST_EXPERTS = ((64, 512, 256), (64, 512, 384))


def linear_shapes():
    """[N, K] of every FP8 Linear above."""
    shapes = set()
    for hidden, mlp, rows, widths in LINEARS.values():
        shapes |= {(n, hidden) for n in (*rows, 2 * mlp)}
        shapes |= {(hidden, k) for k in (*widths, mlp)}
    return sorted(shapes)


def swiglu_shapes():
    """[N, K] of every fused gate/up projection above."""
    return sorted({(2 * mlp, hidden) for hidden, mlp, _, _ in LINEARS.values()})


def expert_shapes(experts=None):
    """(gate/up, down) [E, N, K] of every mixture of experts above, or of `experts`."""
    experts = EXPERTS.values() if experts is None else experts
    return sorted(((e, 2 * i, h), (e, h, i)) for e, h, i in experts)


def expert_blocks():
    """(block_m, expected_m) of ninetyfive's grouped layouts: expert blocks of 32 rows up to
    16 rows per expert, of 64 up to 64 (FP8) or 32 (BF16), and of 128 past that."""
    yield from ((32, m) for m in range(1, 17))
    yield from ((64, m) for m in range(16, 65))
    yield from ((128, m) for m in range(32, MAX_ROWS_PER_EXPERT + 1))


def tasks():
    """(kind, shape, SMs, uniform_k_scales): no two compile the same kernel. The ones with
    the most kernels first."""
    fp8 = [(sms, uks) for sms in NUM_SMS for uks in UNIFORM_K_SCALES]
    for shape in linear_shapes():
        yield from (("linear", shape, sms, uks) for sms, uks in fp8)
    for shape in swiglu_shapes():
        yield from (("swiglu", shape, sms, uks) for sms, uks in fp8)
    for gate_up, down in expert_shapes():
        for sms, uks in fp8:
            yield "experts_swiglu", gate_up, sms, uks
            # Down, and gate/up under a LoRA (its SwiGLU adds the adapter's delta).
            yield "experts_fp8", down, sms, uks
            yield "experts_fp8", gate_up, sms, uks
        for sms in NUM_SMS:
            yield "experts_bf16", gate_up, sms, False
            yield "experts_bf16", down, sms, False
    # The tests' shapes, less those a model above already has.
    models = set(linear_shapes()), set(swiglu_shapes())
    for sms in TEST_SMS:
        yield from (("linear", shape, sms, False) for shape in TEST_LINEARS if shape not in models[0])
        yield from (("swiglu", shape, sms, False) for shape in TEST_SWIGLUS if shape not in models[1])
        for gate_up, down in expert_shapes(TEST_EXPERTS):
            yield "experts_swiglu", gate_up, sms, False
            for shape in (gate_up, down):
                yield "experts_fp8", shape, sms, False
                yield "experts_bf16", shape, sms, False


def precompile(task):
    kind, shape, sms, uks = task
    if kind == "linear":
        kernels = {
            deep_gemm.precompile_fp8_gemm_nt(m, *shape, sms, uniform_k_scales=uks)
            for m in range(1, MAX_ROWS + 1)
        }
    elif kind == "swiglu":
        kernels = set(deep_gemm.precompile_fp8_gemm_nt_swiglu(*shape, sms, uniform_k_scales=uks))
    elif kind == "experts_swiglu":
        kernels = {
            deep_gemm.precompile_m_grouped_fp8_gemm_nt_contiguous_swiglu(
                *shape, block_m, sms, uniform_k_scales=uks
            )
            for block_m in (32, 64, 128)
        }
    elif kind == "experts_fp8":
        kernels = {
            deep_gemm.precompile_m_grouped_fp8_gemm_nt_contiguous(
                *shape, block_m, expected_m, sms, uniform_k_scales=uks
            )
            for block_m, expected_m in expert_blocks()
        }
    else:
        kernels = {
            deep_gemm.precompile_m_grouped_bf16_gemm_nt_contiguous(
                *shape, block_m, expected_m, sms
            )
            for block_m, expected_m in expert_blocks()
        }
    return kind, len(kernels)


if __name__ == "__main__":
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    start, counts = time.monotonic(), {}
    # Workers that import deep_gemm themselves.
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for kind, count in pool.imap_unordered(precompile, list(tasks())):
            counts[kind] = counts.get(kind, 0) + count
    print(f"{sum(counts.values())} kernels in {time.monotonic() - start:.0f}s: {counts}")
