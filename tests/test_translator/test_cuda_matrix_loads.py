"""Loads of CUDA tensor fragments through a reference to a record."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

_LOAD = """
struct Tile { int x[COUNT]; };
__device__ void load(Tile& t, const int* rows, int slot) {
    int* words = (int*)t.x;
    const int* row = rows + 4 * slot;
    asm volatile("ldmatrix.sync.aligned.m8n8.xCOUNT.b16 {REGS}, [PTR];"
        : OUTPUTS : "l"(row));
}
__global__ void k(const int* input, int* out) {
    __shared__ int rows[256];
    int tx = int(threadIdx.x);
    for (int i = 0; i < 4; ++i) rows[4*tx+i] = input[4*tx+i];
    __syncthreads();
    Tile t;
    load(t, rows, (tx & 32) + ((tx * 13 + 7) & 31));
    for (int i = 0; i < COUNT; ++i) out[COUNT*tx+i] = t.x[i];
}
"""


def _source(count):
    return (
        _LOAD.replace("COUNT", str(count))
        .replace("REGS", ", ".join(f"%{i}" for i in range(count)))
        .replace("PTR", f"%{count}")
        .replace("OUTPUTS", ", ".join(f'"=r"(words[{i}])' for i in range(count)))
    )


def _import(tmp_path, source):
    path = tmp_path / "load.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("count", [2, 4])
def test_the_inlined_load_leaves_no_unreachable_definition(tmp_path, count):
    code = _import(tmp_path, _source(count))
    assert "cgl_ldmatrix" not in code
    assert "__shfl_sync" in code


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("target", ["directx", "vulkan", "wgsl"])
def test_load_permuted_rows_into_array_members(tmp_path, target, count):
    values = [i * 103 - 4711 for i in range(256)]
    guard = [-9001] * 4
    src, out = kernel_values(
        tmp_path,
        _source(count),
        target,
        [("i", values), ("i", [0] * (count * 64) + guard)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [64, 1, 1]},
    )
    # Four adjacent lanes receive a row, one word each. Each group
    # of eight source lanes supplies a different matrix in each warp.
    expected = []
    for tx in range(64):
        for matrix in range(count):
            sender = 8 * matrix + (tx % 32) // 4
            slot = (tx & 32) + ((13 * sender + 7) % 32)
            expected.append(values[4 * slot + tx % 4])
    assert src == values
    assert out == expected + guard


def test_a_user_function_with_an_instruction_name_stays(tmp_path):
    source = "__device__ int cgl_ldmatrix_x1(int x) { return x + 17; }\n" + _source(2)
    assert "cgl_ldmatrix_x1(" in _import(tmp_path, source)


def test_another_live_load_keeps_its_shared_definition(tmp_path):
    source = (
        _source(2)
        .replace(
            "Tile t;",
            """
        const int* row = rows + tx * 4;
        int d0, d1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
            : "=r"(d0), "=r"(d1) : "l"(row));
        Tile t;""",
        )
        .replace("= t.x[i];", "= t.x[i] + d0 + d1;")
    )
    code = _import(tmp_path, source)
    # The load into separate locals can stay a call. Its definition is
    # still needed even after the load into the array was expanded.
    assert code.count("cgl_ldmatrix_x2(") == 2
