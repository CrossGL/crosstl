"""Host-dependent OpenCL C grid values must survive a native round trip."""

import pytest

import crosstl
from crosstl.backend.OpenCL.work_items import OpenCLWorkItemUnsupportedError
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def test_an_opencl_round_trip_keeps_the_enqueued_grid_and_size_t(tmp_path):
    source = """
        size_t start(uint axis) { return get_global_offset(axis); }
        kernel void k(global ulong* outp, uint d) {
            size_t id = get_global_id(d);
            size_t index = id - start(d);
            outp[index] = get_work_dim() + get_enqueued_local_size(d);
        }
    """
    native = translate(tmp_path, source, "grid.cl")
    exported = crosstl.translate(
        str(tmp_path / "grid.cl"), backend="cgl", format_output=False
    )
    roundtrip = translate(tmp_path, exported, "grid.cgl")
    for code in (native, roundtrip):
        assert "size_t id = get_global_id(d);" in code
        assert "get_global_offset(axis)" in code
        assert "get_work_dim()" in code
        assert "get_enqueued_local_size(d)" in code
        assert "get_num_groups" not in code


def test_an_explicit_size_t_cast_keeps_the_device_width_before_subtraction(tmp_path):
    code = translate(
        tmp_path,
        """
        kernel void reduce(global ulong* outp, ulong count) {
            size_t id = get_global_id(0);
            outp[id] = (size_t)(count) - id;
        }
        """,
        "reduce.cl",
    )
    assert "size_t id = get_global_id(0);" in code
    assert "((size_t)(count)) - id" in code


@pytest.mark.parametrize(
    "call, reason",
    [
        ("size_t()", "size_t takes one argument"),
        ("size_t(1, 2)", "size_t takes one argument"),
        ("size_t(ivec2(1, 2))", "vector does not convert to a scalar"),
    ],
)
def test_size_t_casts_do_not_drop_arguments_or_lanes(tmp_path, call, reason):
    shader = """
        shader Bad {
            compute {
                buffer u64* outp;
                void main() { outp[0] = CAST; }
            }
        }
    """.replace("CAST", call)
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        translate(tmp_path, shader, "bad.cgl")


def test_native_dimension_is_evaluated_once(tmp_path):
    source = """
        kernel void k(global ulong* outp) {
            uint d = 0;
            outp[0] = get_global_offset(d++);
            outp[1] = d;
        }
    """
    code = translate(tmp_path, source, "once.cl")
    assert "get_global_offset((d++))" in code
    assert code.count("d++") == 1


def test_user_defined_work_item_names_keep_their_bodies(tmp_path):
    code = translate(
        tmp_path,
        """
        uint get_work_dim() { return 17u; }
        kernel void k(global uint* outp) { outp[0] = get_work_dim(); }
    """,
        "local.cl",
    )
    assert "return 17u;" in code
    assert "outp[0] = cgl_get_work_dim();" in code


@pytest.mark.parametrize(
    "call",
    [
        "get_work_dim(0)",
        "get_global_id()",
        "get_local_linear_id(0)",
        "get_global_size(1.0)",
        "get_global_offset(ivec2(1, 2))",
    ],
)
def test_malformed_work_item_queries_are_refused(tmp_path, call):
    shader = """
        shader Bad {
            compute {
                buffer u64* outp;
                void main() { outp[0] = QUERY; }
            }
        }
    """.replace("QUERY", call)
    with pytest.raises(OpenCLLoweringRefused, match=call.split("(")[0]):
        translate(tmp_path, shader, "bad.cgl")


def test_a_native_grid_import_cannot_leak_to_other_targets(tmp_path):
    source = "kernel void k(global uint* outp) { outp[0] = get_work_dim(); }"
    translate(tmp_path, source, "dim.cl")
    with pytest.raises(OpenCLWorkItemUnsupportedError, match="get_work_dim"):
        crosstl.translate(
            str(tmp_path / "dim.cl"), backend="directx", format_output=False
        )
