"""OpenCL C vector offsets address scalar elements and never require vector pointer casts."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def _vector(tmp_path, body):
    source = f"""shader Vector {{
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer readonly float* source;
            buffer float* target;
            buffer float16* halves;
            void main() {{ {body} }}
        }}
    }}"""
    return translate(tmp_path, source, "probe.cgl")


@pytest.mark.parametrize("width", (2, 3, 4))
def test_vector_memory_uses_the_scalar_pointer(tmp_path, width):
    code = _vector(
        tmp_path,
        f"""
        vec{width} x = vload{width}(1u, source + 1u);
        vstore{width}(x, 3u, target);
    """,
    )
    assert f"vload{width}(1u," in code
    assert f"vstore{width}(x, 3u, target)" in code
    assert f"float{width}*" not in code


@pytest.mark.parametrize("mode", ("", "_rte", "_rtp", "_rtn", "_rtz"))
def test_aligned_stores_keep_their_rounding_and_padding(tmp_path, mode):
    code = _vector(
        tmp_path,
        f"""
        vec3 data = vloada_half3(2u, halves);
        vstorea_half3{mode}(data, 1u, halves);
    """,
    )
    assert (
        "#ifdef cl_khr_fp16 #pragma OPENCL EXTENSION cl_khr_fp16 : enable #endif"
        in code
    )
    assert "vloada_half3(2u, halves)" in code
    assert f"vstorea_half3{mode}(data, 1u, halves)" in code


def test_local_arrays_preserve_stride_without_assuming_vector_alignment(tmp_path):
    code = _vector(
        tmp_path,
        """
        float16 data[8];
        vstorea_half3_rtn(vec3(1.0), 1u, data);
        target[0] = vloada_half3(1u, data).y;
    """,
    )
    assert "vstore_half3_rtn(" in code
    assert "vload_half3(0," in code
    assert code.count("data + (size_t)(1u) * 4u") == 2


@pytest.mark.parametrize(
    "body,reason",
    (
        ("vstore2(vec2(1.0), 0, source);", "writable"),
        ("vstore2(ivec2(1), 0, target);", "matching value"),
        ("target[0] = vload_half(2, source);", "half storage"),
        ("target[0] = vload2(1.5, source).y;", "integer scalar"),
        ("target[0] = vload2(1, 2.0).y;", "pointer"),
        ("float a[5]; target[0] = vload4(1, a).x;", "beyond the array"),
        ("float16 a[6]; target[0] = vloada_half3(1, a).z;", "beyond the array"),
    ),
)
def test_invalid_storage_is_refused(tmp_path, body, reason):
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        _vector(tmp_path, body)
