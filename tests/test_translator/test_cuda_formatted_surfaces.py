"""Storage images whose bound view decides the texel format store through a formatted surface access.

HLSL ``RWTexture2D<unorm float4>`` imports as ``@format(unknown) @texel(unorm, vec4) image2D``: the texel is a
normalized float of whatever format the bound view has, so no raw surface element fits it. CUDA stores it with
PTX ``sust.p``, which converts the value to the surface's format and counts x in samples (PTX ISA, "Surface
Instructions: sust"), and refuses a load, which PTX has only unformatted. HIP loads and stores it through the image
descriptor's format with ``__ockl_image_load_*`` and ``__ockl_image_store_*`` (hip/amd_detail/ockl_image.h).
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.cuda_formatted_surfaces import (
    FormattedSurfaceTexel,
    formatted_surface_texel,
    image_dimension,
)
from crosstl.translator.codegen.hlsl_image_formats import CROSSGL_TEXEL_TYPES
from crosstl.translator.codegen.lowering_refusals import LoweringRefused

BACKENDS = ["cuda", "hip"]

HLSL = """
RWStructuredBuffer<float> fin : register(u0);
RWTexture2D<unorm float4> img : register(u1);
RWTexture2D<snorm float> simg : register(u2);
RWTexture1D<unorm float2> img1 : register(u3);
RWTexture3D<unorm float4> img3 : register(u4);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float v = fin[id.x];
    img[id.xy] = float4(v, 0.5, 0.75, 1.0);
    simg[id.xy] = -v;
    img1[id.x] = float2(v, 0.2);
    img3[id] = float4(v, v, v, v);
}
"""

PROGRAM = """
shader Probe {{
    compute {{
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        {declaration}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            ivec2 p = ivec2(int(i), 0);
            {body}
        }}
    }}
}}
"""


def _translate_hlsl(tmp_path, backend, source=HLSL):
    path = tmp_path / "images.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _translate(tmp_path, backend, declaration, body):
    path = tmp_path / "images.cgl"
    path.write_text(PROGRAM.format(declaration=declaration, body=body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "--offload-device-only",
            "-c",
            "out.hip",
        ]
    else:
        return
    result = subprocess.run(
        command, capture_output=True, text=True, cwd=tmp_path, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_normalized_texel_types_are_formatted():
    assert formatted_surface_texel(
        ["unorm", "vec4"], CROSSGL_TEXEL_TYPES
    ) == FormattedSurfaceTexel("unorm_vec4", "unorm", 4)
    assert formatted_surface_texel(
        ["snorm", "float"], CROSSGL_TEXEL_TYPES
    ) == FormattedSurfaceTexel("snorm_float", "snorm", 1)
    assert formatted_surface_texel(["unorm", "uvec4"], CROSSGL_TEXEL_TYPES) is None
    assert formatted_surface_texel(["vec4"], CROSSGL_TEXEL_TYPES) is None
    assert formatted_surface_texel(["half", "vec4"], CROSSGL_TEXEL_TYPES) is None
    assert FormattedSurfaceTexel("unorm_vec2", "unorm", 2).spelled == (
        "@texel(unorm, vec2)"
    )


def test_image_dimensions():
    assert image_dimension("image2D") == "2D"
    assert image_dimension("image2DArray") == "2DArray"
    assert image_dimension("image1DArray") == "1DArray"
    assert image_dimension("image3D") == "3D"
    assert image_dimension("image1D") == "1D"
    assert image_dimension("imageCube") is None
    assert image_dimension("image2DMS") is None


def test_cuda_stores_through_sust_p_at_sample_coordinates(tmp_path):
    code = _translate_hlsl(tmp_path, "cuda")
    for geometry, coordinates, values in (
        ("2d", "{%1, %2}", "{%3, %4, %5, %6}"),
        ("1d", "{%1}", "{%2, %3, %4, %5}"),
        ("3d", "{%1, %2, %3, %3}", "{%4, %5, %6, %7}"),
    ):
        assert f'"sust.p.{geometry}.v4.b32.trap [%0, {coordinates}], {values};"' in code
    # The coordinate is passed once, and x is not scaled to bytes.
    assert re.search(
        r"cgl_formatted_store_2d\(img, make_uint2\([^;]*\), make_float4\(v, 0\.5f", code
    )
    assert "sizeof" not in code.split("compute_main")[-1]
    assert "surf2Dwrite" not in code
    _compile(tmp_path, code, "cuda")


def test_hip_stores_through_the_image_descriptor_format(tmp_path):
    code = _translate_hlsl(tmp_path, "hip")
    for suffix, coordinates in (
        ("2D", "int2((int)coord.x, (int)coord.y).data"),
        ("1D", "(int)coord"),
        ("3D", "int4((int)coord.x, (int)coord.y, (int)coord.z, 0).data"),
    ):
        assert f"__ockl_image_store_{suffix}(" in code
        assert re.search(
            rf"__ockl_image_store_{suffix}\(\s*\(unsigned int ADDRESS_SPACE_CONSTANT\*\)"
            rf"surface,\s*{re.escape(coordinates)},\s*value\.data\);",
            code,
        )
    assert "surf2Dwrite" not in code
    _compile(tmp_path, code, "hip")


@pytest.mark.parametrize("backend", BACKENDS)
def test_narrow_values_take_the_texel_fill(tmp_path, backend):
    declaration = (
        "@format(unknown) @texel(unorm, vec2) image2D img;\n"
        "@format(unknown) @texel(snorm, float) image2D simg;"
    )
    body = (
        "imageStore(img, p, vec2(fin[i], 0.5));\n"
        "            imageStore(simg, p, -fin[i]);"
    )
    code = _translate(tmp_path, backend, declaration, body)
    assert "return make_float4(v.x, v.y, 0.0f, 1.0f);" in code
    assert "return make_float4(v, v, v, v);" in code
    assert re.search(r"cgl_formatted_store_2\w*\(img, p, cgl_formatted_texel2\(", code)
    assert re.search(r"cgl_formatted_store_2\w*\(simg, p, cgl_formatted_texel1\(", code)
    _compile(tmp_path, code, backend)


def test_cuda_refuses_a_formatted_load(tmp_path):
    with pytest.raises(LoweringRefused, match="PTX has no formatted surface load"):
        _translate(
            tmp_path,
            "cuda",
            "@format(unknown) @texel(unorm, vec4) image2D img;",
            "outp[i] = imageLoad(img, p).x;",
        )


def test_hip_loads_through_the_image_descriptor_format(tmp_path):
    declaration = (
        "@format(unknown) @texel(unorm, vec4) image2D img;\n"
        "@format(unknown) @texel(snorm, float) image1D simg;"
    )
    body = (
        "vec4 t = imageLoad(img, p);\n"
        "            float s = imageLoad(simg, int(i));\n"
        "            outp[i] = t.y + s;"
    )
    code = _translate(tmp_path, "hip", declaration, body)
    assert re.search(r"float4 t = cgl_formatted_load_2D\(img, p\);", code)
    assert re.search(r"float s = cgl_formatted_load_1D1\(simg, ", code)
    assert "texel.data = __ockl_image_load_2D(" in code
    assert "return texel.x;" in code
    _compile(tmp_path, code, "hip")


def test_layered_images_store_on_hip_and_are_refused_on_cuda(tmp_path):
    declaration = "@format(unknown) @texel(unorm, vec4) image2DArray img;"
    body = "imageStore(img, ivec3(p, 2), vec4(fin[i]));"
    code = _translate(tmp_path, "hip", declaration, body)
    assert "int4((int)coord.x, (int)coord.y, (int)coord.z, 0).data" in code
    assert "__ockl_image_store_2Da(" in code
    _compile(tmp_path, code, "hip")
    with pytest.raises(LoweringRefused, match="image2DArray has no formatted surface"):
        _translate(tmp_path, "cuda", declaration, body)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cube_images_are_refused(tmp_path, backend):
    with pytest.raises(LoweringRefused, match="imageCube has no formatted surface"):
        _translate(
            tmp_path,
            backend,
            "@format(unknown) @texel(unorm, vec4) imageCube img;",
            "imageStore(img, ivec3(p, 1), vec4(fin[i]));",
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_integer_images_with_normalized_texels_are_refused(tmp_path, backend):
    with pytest.raises(LoweringRefused, match="holds int texels"):
        _translate(
            tmp_path,
            backend,
            "@format(unknown) @texel(unorm, vec4) iimage2D img;",
            "imageStore(img, p, ivec4(1));",
        )
