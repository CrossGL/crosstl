"""The entry points of the pinned MLX ``quantized.metal``, in source order.

``instantiate_quantized_all_groups`` walks the element types, then
``instantiate_quantized_all_bits`` the group sizes 32, 64 and 128, and
``instantiate_quantized_all`` each of 1, 2, 3, 4, 5, 6 and 8 bits. For one
type, group size and width, ``instantiate_quantized_all`` names 46 kernels:
the matrix-matrix kernels, the matrix-vector kernels, ``affine_qvm``, its
split-K form, the simple kernels, ``affine_gather_qmm_rhs``, ``affine_qmv_quad``
and ``affine_qmv_wide``. After the seven widths of one group size,
``instantiate_qmv_mma_all`` adds three ``affine_qmv_mma`` tiles for every width
but 1. Every name and parameter below follows those macros, and
``discovered_entries`` returns CrossTL's own entry discovery of the file, which
the native gates compare with them.
"""

import functools
from pathlib import Path

SOURCE = "mlx/backend/metal/kernels/quantized.metal"
TYPES = (("float", "float32"), ("float16_t", "float16"), ("bfloat16_t", "bfloat16"))
GROUP_SIZES = (32, 64, 128)
BITS = (1, 2, 3, 4, 5, 6, 8)
MMA_BITS = (2, 3, 4, 5, 6, 8)
UNIT_ENTRY_COUNT = 3060

# instantiate_qmm_all: (kernel, ((aligned_n, batched), ...)), every tile 32x32x32.
QMM_KERNELS = (
    ("affine_qmm_t", ((0, 0), (0, 1), (1, 0), (1, 1))),
    ("affine_qmm_t_splitk", ((0, 0), (1, 0))),
    ("affine_gather_qmm_t", ((0, 0), (1, 0))),
    ("affine_qmm_n", ((0, 0), (0, 1))),
    ("affine_gather_qmm_n", ((0, 0),)),
)
# instantiate_qmv_all: (kernel, partial_rows), each with and without batching;
# four results per thread.
QMV_KERNELS = (("affine_qmv", 0), ("affine_qmv_fast", 0), ("affine_qmv_fast", 1))
QMV_RESULTS_PER_THREAD = 4
QVM_SPLIT_K = (8, 32)
SIMPLE_KERNELS = (
    "affine_gather_qmv",
    "affine_gather_qmv_fast",
    "affine_gather_qvm",
    "affine_quantize",
    "affine_dequantize",
)
QUAD_D = (64, 128)
# instantiate_qmv_wide_all: vectors per threadgroup, each with eight K lanes.
WIDE_VECTORS = (2, 3, 4, 5, 6, 7, 8)
WIDE_K_LANES = 8
# instantiate_qmv_mma_all: (wk, bn, tm).
MMA_TILES = ((4, 16, 1), (4, 16, 2), (4, 32, 1))


def _one_width(itype, dtype, group_size, bits):
    base = {"itype": itype, "dtype": dtype, "groupSize": group_size, "bits": bits}
    stem = f"{itype}_gs_{group_size}_b_{bits}"
    for kernel, variants in QMM_KERNELS:
        for aligned_n, batched in variants:
            name = f"{kernel}_{stem}_hgs_0_alN_{aligned_n}_batch_{batched}_bm_32_bn_32"
            yield name, {
                "kernel": kernel,
                **base,
                "alignedN": bool(aligned_n),
                "batched": bool(batched),
                "tile": (32, 32, 32),
            }
    for kernel, partial_rows in QMV_KERNELS:
        for batched in (0, 1):
            name = (
                f"{kernel}_{stem}_hgs_0_batch_{batched}_pr_{partial_rows}"
                f"_r_{QMV_RESULTS_PER_THREAD}"
            )
            yield name, {
                "kernel": kernel,
                **base,
                "batched": bool(batched),
                "partialRows": bool(partial_rows),
                "resultsPerThread": QMV_RESULTS_PER_THREAD,
            }
    for batched in (0, 1):
        yield f"affine_qvm_{stem}_hgs_0_batch_{batched}", {
            "kernel": "affine_qvm",
            **base,
            "batched": bool(batched),
        }
    for split_k in QVM_SPLIT_K:
        yield f"affine_qvm_splitk_{stem}_spk_{split_k}", {
            "kernel": "affine_qvm_splitk",
            **base,
            "splitK": split_k,
        }
    for kernel in SIMPLE_KERNELS:
        yield f"{kernel}_{stem}_hgs_0", {"kernel": kernel, **base}
    for transpose in (0, 1):
        yield f"affine_gather_qmm_rhs_{stem}_hgs_0_t_{transpose}", {
            "kernel": "affine_gather_qmm_rhs",
            **base,
            "transpose": bool(transpose),
        }
    for d in QUAD_D:
        for batched in (0, 1):
            yield f"affine_qmv_quad_{stem}_d_{d}_batch_{batched}", {
                "kernel": "affine_qmv_quad",
                **base,
                "d": d,
                "batched": bool(batched),
            }
    for vectors in WIDE_VECTORS:
        for batched in (0, 1):
            name = f"affine_qmv_wide_{stem}_nv_{vectors}_kl_{WIDE_K_LANES}_batch_{batched}"
            yield name, {
                "kernel": "affine_qmv_wide",
                **base,
                "vectors": vectors,
                "kLanes": WIDE_K_LANES,
                "batched": bool(batched),
            }


def instantiations():
    """``(entry, info)`` for every entry, in quantized.metal's order."""
    for itype, dtype in TYPES:
        for group_size in GROUP_SIZES:
            for bits in BITS:
                yield from _one_width(itype, dtype, group_size, bits)
            for bits in MMA_BITS:
                stem = f"{itype}_gs_{group_size}_b_{bits}"
                for wk, bn, tm in MMA_TILES:
                    yield f"affine_qmv_mma_{stem}_wk_{wk}_bn_{bn}_tm_{tm}", {
                        "kernel": "affine_qmv_mma",
                        "itype": itype,
                        "dtype": dtype,
                        "groupSize": group_size,
                        "bits": bits,
                        "wk": wk,
                        "bn": bn,
                        "tm": tm,
                    }


ALL = dict(instantiations())
KERNELS = tuple(dict.fromkeys(info["kernel"] for info in ALL.values()))


def entries(*kernels):
    """``{entry: info}`` of the given kernels, in source order."""
    assert set(kernels) <= set(KERNELS), set(kernels) - set(KERNELS)
    return {name: info for name, info in ALL.items() if info["kernel"] in kernels}


def excluded(*kernels):
    """The other kernels of the unit, in order of first instantiation."""
    return tuple(kernel for kernel in KERNELS if kernel not in kernels)


@functools.lru_cache(maxsize=None)
def discovered_entries(root):
    """CrossTL's entry discovery of the pinned file under ``root``."""
    from crosstl.translator.entry_discovery import ENTRY_DISCOVERY_AVAILABLE
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()
    source = Path(root) / SOURCE
    discovery = SOURCE_REGISTRY.get("metal").discover_entry_points(
        source.read_text(encoding="utf-8"),
        file_path=str(source),
        include_paths=[str(root)],
    )
    assert discovery.status == ENTRY_DISCOVERY_AVAILABLE
    return tuple(entry.name for entry in discovery.entries)
