"""A selected kernel, not the module, owns its DirectX workgroup storage."""

import pytest

import crosstl
from crosstl.project.directx_toolchain import dxc_profile_for_source
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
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


def _translate(tmp_path, source, entry=None, *, backend="dx11"):
    # Exercise the fixed storage limit on Direct3D 11, which cannot request more.
    path = tmp_path / "tiles.cu"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend=backend,
        entry_point=entry,
        source_options={"threadgroup_size": [4, 1, 1]},
        format_output=False,
    )


@pytest.mark.parametrize("backend, entry", [("directx", None), ("dx12", "combined")])
def test_only_combined_requests_more_group_memory(tmp_path, backend, entry):
    code = _translate(tmp_path, _HELPERS + _SEPARATE + _BOTH, entry, backend=backend)
    assert code.count("GroupSharedLimit") == 1
    # The combined kernel is last, or the only entry if selected.
    _, limit, tail = code.partition("[GroupSharedLimit(32784)]")
    assert limit and tail.count("[numthreads(") == 1
    assert dxc_profile_for_source("cs_6_0", code) == "cs_6_10"


def test_the_default_target_keeps_the_old_profile_at_32_kib(tmp_path):
    helpers = _HELPERS.replace("4100", "4096")
    code = _translate(tmp_path, helpers + _BOTH, backend="directx")
    assert "GroupSharedLimit" not in code
    assert dxc_profile_for_source("cs_6_0", code) == "cs_6_0"


@pytest.mark.parametrize("backend", ["dx11", "hlsl-vulkan"])
def test_report_only_the_oversized_entry_after_a_pointer_retry(tmp_path, backend):
    with pytest.raises(DirectXSharedArrayOverflow) as error:
        _translate(tmp_path, _HELPERS + _SEPARATE + _BOTH, backend=backend)
    assert "32768 bytes in combined (32784 bytes)" in str(error.value)
    assert "other" not in str(error.value)


@pytest.mark.parametrize("entry", [None, "combined"])
def test_excess_shared_storage_stops_the_lowered_render(tmp_path, monkeypatch, entry):
    render = HLSLCodeGen.generate_hlsl_program_with_resource_access_variants
    rendered = []

    def track_render(generator, ast, *args, **kwargs):
        # The private-pointer attempt can precede shared array lowering.
        # Only the lowered attempt knows the two backing arrays.
        rendered.extend(ast.annotations.get("cuda_shared_arrays", ()))
        return render(generator, ast, *args, **kwargs)

    monkeypatch.setattr(
        HLSLCodeGen, "generate_hlsl_program_with_resource_access_variants", track_render
    )
    with pytest.raises(DirectXSharedArrayOverflow, match="32784 bytes"):
        _translate(tmp_path, _HELPERS + _SEPARATE + _BOTH, entry)
    assert rendered == []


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


@pytest.mark.parametrize(
    "guard",
    [
        "return;",
        "if (lane == 0u) return; else return;",
        "for (int j = 0; j < 0; ++j)",
        "while (false)",
        "bool use_second = false; if (use_second)",
    ],
)
def test_unreachable_access_does_not_charge_the_second_array(tmp_path, guard):
    store = "b[i % 4096u] = src[lane] + 10;"
    body = _BOTH.replace(store, "").replace(" + b[(i ^ 1u) % 4096u]", "")
    body = (
        body.rstrip()[:-1]
        + guard
        + " {"
        + store
        + " dst[lane] = b[(i ^ 1u) % 4096u]; } }"
    )
    code = _translate(tmp_path, _HELPERS + body)
    assert "GroupSync" in code


def test_helper_with_disabled_access_can_be_eliminated(tmp_path):
    helper = """
    __device__ int maybe(bool enable, int* p, unsigned lane) {
        if (enable) { p[lane] = 10; return p[lane ^ 1u]; }
        return 0;
    }
    """
    body = _BOTH.replace("b[i % 4096u] = src[lane] + 10;", "")
    code = _translate(
        tmp_path,
        _HELPERS
        + helper
        + body.replace("b[(i ^ 1u) % 4096u]", "maybe(false, b, lane)"),
    )
    assert "GroupSync" in code


def test_host_bound_only_counts_before_mutation(tmp_path):
    body = (
        _BOTH.replace("int *dst)", "int *dst, int n)").replace(
            "unsigned lane =",
            "int bound = n / 2; for (int j = 0; j < bound; ++j) { unsigned lane =",
        )
        + "}"
    )
    with pytest.raises(DirectXSharedArrayOverflow):
        _translate(tmp_path, _HELPERS + body)
    _translate(tmp_path, _HELPERS + body.replace("for (int j", "bound = 0; for (int j"))


@pytest.mark.parametrize(
    "integer, bound",
    [
        ("int", "int part = n / 65536; int bound = part / 65536;"),
        ("unsigned", "unsigned part = n / 65536u; unsigned bound = part / 65536u;"),
        ("int", "int bound = -1;"),
        ("int", "int bound = n / 2; for (int j = 1; j > 0; j = bound = 0) {}"),
        ("int", "int bound = n / 2; for (int j = 0; j < 1; ++j, bound = 0) {}"),
        ("int", "int bound = n / 2; reset(bound);"),
    ],
)
def test_zero_trip_bounds_do_not_require_storage(tmp_path, integer, bound):
    body = (
        _BOTH.replace("int *dst)", f"int *dst, {integer} n)").replace(
            "unsigned lane =",
            f"{bound} for ({integer} j = 0; j < bound; ++j) {{ unsigned lane =",
        )
        + "}"
    )
    reset = "__device__ void reset(int &v) { v = 0; }"
    _translate(tmp_path, _HELPERS + reset + body)


@pytest.mark.parametrize(
    "parameter, argument",
    [("int", "n / 65536"), ("short", "n"), ("int", "-1")],
)
def test_converted_or_reduced_arguments_are_not_full_width_inputs(
    tmp_path, parameter, argument
):
    helper = (
        _BOTH.replace('extern "C" __global__', "__device__")
        .replace("int *dst)", f"int *dst, {parameter} limit)")
        .replace(
            "unsigned lane =",
            "int bound = limit / 65536; for (int j = 0; j < bound; ++j) { unsigned lane =",
        )
        + "}"
    )
    kernel = f"""
    extern "C" __global__ void entry(const int *src, int *dst, int n) {{
        combined(src, dst, {argument});
    }}
    """
    # The SPIR-V path also checks the fixed limit and supports exact 16-bit types.
    _translate(tmp_path, _HELPERS + helper + kernel, backend="hlsl-vulkan")


@pytest.mark.parametrize("entry", ["one", "other", "combined"])
def test_selected_entry_executes_at_or_below_the_limit(tmp_path, entry):
    # 'other' reuses a 16,400 byte allocation. 'combined' uses exactly 32 KiB.
    helpers = _HELPERS.replace("4100", "4096") if entry == "combined" else _HELPERS
    code = _translate(tmp_path, helpers + _SEPARATE + _BOTH, entry, backend="directx")
    _, dst = run_code(tmp_path, "hlsl", code, [("i", [1, 2, 3, 4]), ("i", [-1] * 5)], 1)
    extra = 10 if entry == "combined" else 20
    assert dst == [extra + 4, extra + 2, extra + 8, extra + 6, -1]
