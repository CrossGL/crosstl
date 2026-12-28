"""A selected kernel, not the module, owns its DirectX workgroup storage."""

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_shared_array_outputs import (
    DirectXSharedArrayOverflow,
)
from tests.kernel_value_helpers import run_code

_HELPERS = """
__device__ void first(int** ptr) { __shared__ int tile[4096]; *ptr = tile; }
__device__ void second(int** ptr) { __shared__ int tile[4100]; *ptr = tile; }
"""


def _entry(name, left, right):
    return f"""
extern "C" __global__ void {name}(const int *src, int *dst) {{
    int* a = nullptr;
    int* b = nullptr;
    {left}(&a);
    {right}(&b);
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + lane;
    a[i % 4096u] = src[lane];
    b[i % 4096u] = src[lane] + 10;
    __syncthreads();
    dst[lane] = a[(i ^ 1u) % 4096u] + b[(i ^ 1u) % 4096u];
}}
"""


_BOTH = _entry("combined", "first", "second")
_SEPARATE = _entry("one", "first", "first") + _entry("other", "second", "second")


def _translate(tmp_path, source, entry=None):
    path = tmp_path / "tiles.cu"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend="directx",
        entry_point=entry,
        source_options={"threadgroup_size": [4, 1, 1]},
        format_output=False,
    )


def test_report_only_the_oversized_entry_even_after_a_pointer_retry(tmp_path):
    with pytest.raises(DirectXSharedArrayOverflow) as error:
        _translate(tmp_path, _HELPERS + _SEPARATE + _BOTH)
    assert "32768 bytes in combined (32784 bytes)" in str(error.value)
    assert "other" not in str(error.value)


def test_different_entries_and_repeated_calls_do_not_add_their_arrays(tmp_path):
    code = _translate(tmp_path, _HELPERS + _SEPARATE)
    assert code.count("groupshared int") == 2


def test_an_unused_output_array_does_not_count_towards_the_limit(tmp_path):
    body = _BOTH.replace("b[i % 4096u] = src[lane] + 10;", "").replace(
        " + b[(i ^ 1u) % 4096u]", ""
    )
    code = _translate(tmp_path, _HELPERS + body)
    assert "GroupSync" in code


def test_reassigned_pointer_does_not_require_both_possible_backings(tmp_path):
    body = _BOTH.replace("second(&b);", "second(&b); b = a;")
    code = _translate(tmp_path, _HELPERS + body)
    assert "GroupSync" in code


@pytest.mark.parametrize("entry", ["one", "other", "combined"])
def test_selected_entry_executes_at_or_below_the_limit(tmp_path, entry):
    # 'other' reuses a 16,400 byte allocation. 'combined' uses exactly 32 KiB.
    helpers = _HELPERS.replace("4100", "4096") if entry == "combined" else _HELPERS
    code = _translate(tmp_path, helpers + _SEPARATE + _BOTH, entry)
    _, dst = run_code(tmp_path, "hlsl", code, [("i", [1, 2, 3, 4]), ("i", [-1] * 5)], 1)
    extra = 10 if entry == "combined" else 20
    assert dst == [extra + 4, extra + 2, extra + 8, extra + 6, -1]
