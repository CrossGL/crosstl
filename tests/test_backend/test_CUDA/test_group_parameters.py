"""Cooperative-group parameters of CUDA and HIP functions (crosstl/backend/CUDA/group_parameters.py).

A ``thread_block`` or ``thread_block_tile<N>`` parameter is left out of the imported function and its arguments out
of each call: the callee reads the group from the invocation built-ins. Any other group kind keeps its parameter,
so the translation fails closed, and so does a tile query that needs a parent the program does not show.
"""

import re

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

HEADERS = {
    "cu": "#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n",
    "hip": (
        "#include <hip/hip_runtime.h>\n#include <hip/hip_cooperative_groups.h>\n"
        "namespace cg = cooperative_groups;\n"
    ),
}

BLOCK_HELPER = """
__device__ unsigned int scan_step(unsigned int v, volatile unsigned int* s, cg::thread_block cta) {
    s[threadIdx.x] = v;
    cg::sync(cta);
    unsigned int r = s[(threadIdx.x + 1) % blockDim.x] + cta.thread_rank();
    cta.sync();
    return r;
}
__device__ unsigned int by_reference(const cg::thread_block& cta) {
    return cta.thread_rank() + cta.size();
}
__global__ void scan(unsigned int* out) {
    __shared__ unsigned int s[256];
    cg::thread_block cta = cg::this_thread_block();
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = scan_step(threadIdx.x, s, cta) + by_reference(cg::this_thread_block());
}
"""

TILE_HELPER = """
__device__ float tile_sum(cg::thread_block_tile<32> tile, float v) {
    for (int o = tile.size() / 2; o > 0; o /= 2) v += tile.shfl_down(v, o);
    return v + (float)tile.thread_rank();
}
__global__ void sums(float* f) {
    cg::thread_block cta = cg::this_thread_block();
    cg::thread_block_tile<32> t = cg::tiled_partition<32>(cta);
    float r = tile_sum(t, f[threadIdx.x]);
    if (t.thread_rank() == 0) f[blockIdx.x * 8] = r;
}
"""

META_GROUPS = """
__global__ void ranks(unsigned int* out) {
    cg::thread_block cta = cg::this_thread_block();
    cg::thread_block_tile<32> t = cg::tiled_partition<32>(cta);
    cg::thread_block_tile<8> e = cg::tiled_partition<8>(t);
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[4 * i] = t.meta_group_rank();
    out[4 * i + 1] = t.meta_group_size();
    out[4 * i + 2] = e.meta_group_rank() * 100 + e.thread_rank();
    out[4 * i + 3] = e.meta_group_size();
}
"""

PARAMETER_META_GROUP = """
__device__ unsigned int which(cg::thread_block_tile<32> tile) {
    return tile.meta_group_rank();
}
__global__ void k(unsigned int* out) {
    cg::thread_block_tile<32> t = cg::tiled_partition<32>(cg::this_thread_block());
    out[threadIdx.x] = which(t);
}
"""

TARGET_HELPER = """
__device__ unsigned int ranked(unsigned int v, const cg::thread_block& cta) {
    cta.sync();
    return v + cta.thread_rank() * 2u;
}
__global__ void k(unsigned int* out) {
    cg::thread_block cta = cg::this_thread_block();
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = ranked(out[i], cta);
}
"""

THREAD_GROUP = """
__device__ unsigned int rank_of(cg::thread_group g) {
    return g.thread_rank();
}
__global__ void k(unsigned int* out) {
    cg::thread_block cta = cg::this_thread_block();
    out[threadIdx.x] = rank_of(cta);
}
"""

WRONG_ARGUMENT = """
__device__ unsigned int rank_of(cg::thread_block cta, unsigned int v) {
    return cta.thread_rank() + v;
}
__global__ void k(unsigned int* out, cg::thread_block* blocks) {
    out[threadIdx.x] = rank_of(*blocks, 1u);
}
"""


def _write(tmp_path, extension, body):
    path = tmp_path / f"groups.{extension}"
    path.write_text(HEADERS[extension] + body)
    return path


def _crossgl(tmp_path, extension, body):
    return crosstl.translate(
        str(_write(tmp_path, extension, body)), backend="cgl", format_output=False
    )


def _signature(code, name):
    match = re.search(rf"^\S+ {name}\(([^)]*)\)", code, re.MULTILINE)
    assert match, code
    return match.group(1)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_block_parameters_are_left_out_and_read_from_the_workgroup(tmp_path, extension):
    code = _crossgl(tmp_path, extension, BLOCK_HELPER)

    assert _signature(code, "scan_step") == "u32 v, ptr<u32> s"
    assert _signature(code, "by_reference") == ""
    assert "scan_step(gl_LocalInvocationID.x, s)" in code
    assert "by_reference()" in code
    assert code.count("workgroupBarrier();") == 2
    assert "gl_LocalInvocationIndex" in code
    assert "cooperative_groups" not in code.replace(
        "// cooperative_groups thread_block cta maps to the current workgroup", ""
    ).replace("// include <cooperative_groups.h>", "").replace(
        "// include <hip/hip_cooperative_groups.h>", ""
    )


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_tile_parameters_read_their_lane_from_the_local_index(tmp_path, extension):
    code = _crossgl(tmp_path, extension, TILE_HELPER)

    assert _signature(code, "tile_sum") == "f32 v"
    assert "(32 / 2)" in code
    if extension == "cu":
        # A 32-thread tile of the block is a warp; crosstl.translator.semantics.warp emulates its shuffles.
        assert "__shfl_down_sync(0xFFFFFFFFu, v, o)" in code
    assert "f32((gl_LocalInvocationIndex % 32))" in code
    assert re.search(r"tile_sum\(f\[gl_LocalInvocationID\.x\]\)", code)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_meta_group_queries_of_tiles_with_a_known_parent(tmp_path, extension):
    code = _crossgl(tmp_path, extension, META_GROUPS)
    block = "((gl_WorkGroupSize.x * gl_WorkGroupSize.y) * gl_WorkGroupSize.z)"

    assert "(gl_LocalInvocationIndex / (32))" in code
    assert f"(({block} + ((32) - 1)) / (32))" in code
    assert "((gl_LocalInvocationIndex % (32)) / (8))" in code
    assert "((32) / (8))" in code
    assert "meta_group" not in code


def _tiled_partition(ranks, size):
    """CUDA's tiled_partition<size>: consecutive runs of ``size`` thread ranks, in rank order."""
    return [ranks[start : start + size] for start in range(0, len(ranks), size)]


def _evaluate(expression, rank, block):
    """A CrossGL u32 expression of the local index and the workgroup size, with integer division."""
    expression = expression.replace("gl_LocalInvocationIndex", str(rank))
    expression = expression.replace("gl_WorkGroupSize.x", str(block))
    expression = expression.replace("gl_WorkGroupSize.y", "1").replace(
        "gl_WorkGroupSize.z", "1"
    )
    assert re.fullmatch(r"[0-9()+\-*/% ]+", expression), expression
    return eval(expression.replace("/", "//"))  # noqa: S307 - digits and operators only


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_meta_group_queries_compute_tiled_partition_numbering(tmp_path, extension):
    code = _crossgl(tmp_path, extension, META_GROUPS)
    stored = dict(re.findall(r"out\[\(*4 \* i\)(?: \+ (\d)\))?\] = (.+);", code))
    assert sorted(stored) == ["", "1", "2", "3"], code

    # Blocks of whole warps: the tile types' size() is their template size, so a partial last tile has none.
    for block in (32, 64, 96, 256):
        warps = _tiled_partition(list(range(block)), 32)
        for rank in range(block):
            outer = next(i for i, tile in enumerate(warps) if rank in tile)
            eighths = _tiled_partition(warps[outer], 8)
            inner = next(i for i, tile in enumerate(eighths) if rank in tile)
            expected = [
                outer,
                len(warps),
                inner * 100 + eighths[inner].index(rank),
                len(eighths),
            ]
            got = [_evaluate(stored[k], rank, block) for k in ("", "1", "2", "3")]
            assert got == expected, (block, rank)


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize(
    "backend, barrier",
    [
        ("metal", "threadgroup_barrier"),
        ("directx", "MemoryBarrierWithGroupSync"),
        ("opengl", "barrier()"),
        ("vulkan", "OpControlBarrier"),
    ],
)
def test_block_parameter_helpers_translate_to_every_compute_target(
    tmp_path, extension, backend, barrier
):
    path = _write(tmp_path, extension, TARGET_HELPER)
    code = crosstl.translate(str(path), backend=backend)

    assert "cooperative_groups" not in code
    assert barrier in code


@pytest.mark.parametrize("extension, language", [("cu", "CUDA"), ("hip", "HIP")])
def test_meta_group_rank_of_a_tile_parameter_fails_closed(
    tmp_path, extension, language
):
    with pytest.raises(TranslationDiagnostic) as error:
        _crossgl(tmp_path, extension, PARAMETER_META_GROUP)

    assert "meta_group_rank" in str(error.value)
    assert f"{language} cooperative_groups" in str(error.value)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_other_group_parameters_are_not_left_out_and_fail_closed(tmp_path, extension):
    # A thread_group may be any group, so its rank is not the block's: the import refuses it.
    with pytest.raises(TranslationDiagnostic, match="thread_group.thread_rank"):
        _crossgl(tmp_path, extension, THREAD_GROUP)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_an_argument_that_names_no_group_is_refused(tmp_path, extension):
    with pytest.raises(TranslationDiagnostic, match="argument 1 of 'rank_of'"):
        _crossgl(tmp_path, extension, WRONG_ARGUMENT)


COALESCED_TILE = """
__device__ unsigned int lane(cg::thread_block_tile<32> tile) {
    return tile.thread_rank();
}
__global__ void k(unsigned int* out) {
    if (threadIdx.x % 3 == 0) {
        cg::coalesced_group active = cg::coalesced_threads();
        cg::thread_block_tile<32> t = cg::tiled_partition<32>(active);
        out[threadIdx.x] = lane(t);
    }
}
"""


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_a_tile_not_cut_from_the_block_is_refused_as_an_argument(tmp_path, extension):
    with pytest.raises(TranslationDiagnostic, match="argument 1 of 'lane'"):
        _crossgl(tmp_path, extension, COALESCED_TILE)


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("width", ["32U", "0x20", "040", "0b100000", "32UL"])
@pytest.mark.parametrize("mixed", [False, True])
def test_literal_tile_width_matches_the_same_number_of_threads(
    tmp_path, extension, width, mixed
):
    original = _crossgl(tmp_path, extension, TILE_HELPER)
    if mixed:
        body = TILE_HELPER.replace("tiled_partition<32>", f"tiled_partition<{width}>")
    else:
        body = TILE_HELPER.replace("<32>", f"<{width}>")
    assert _crossgl(tmp_path, extension, body) == original


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_octal_partition_with_fewer_lanes_still_mismatches(tmp_path, extension):
    body = TILE_HELPER.replace("tiled_partition<32>", "tiled_partition<020>")
    with pytest.raises(TranslationDiagnostic, match="tile of 16 threads"):
        _crossgl(tmp_path, extension, body)
