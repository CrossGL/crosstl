"""An OpenCL C image and the helper parameter it reaches must have matching element types."""

import pytest

import crosstl
from crosstl.backend.OpenCL.images import (
    OpenCLImageReadUnsupportedError,
    OpenCLImageWriteUnsupportedError,
)
from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import OpenCLToCrossGLConverter
from crosstl.backend.OpenCL.OpenCLLexer import OpenCLLexer
from crosstl.backend.OpenCL.OpenCLParser import OpenCLParser
from tests.test_backend.test_OpenCL.test_codegen import generate_crossgl
from tools.coverage import validators


def _source(kind):
    return f"""
    {kind}4 get(read_only image2d_t t) {{
        return read_image{'ui' if kind == 'uint' else 'i'}(t, (int2)(1, 2));
    }}
    kernel void k(global {kind}4 *outp, read_only image2d_t tex) {{
        outp[0] = get(tex);
    }}
    """


@pytest.mark.parametrize("kind,prefix", [("int", "i"), ("uint", "u")])
def test_only_the_helper_reads_the_image(tmp_path, kind, prefix):
    source = _source(kind)
    crossgl = generate_crossgl(source)
    assert f"get({prefix}texture2D t)" in crossgl
    assert f"{prefix}texture2D tex" in crossgl
    path = tmp_path / "fetch.cl"
    path.write_text(source, encoding="utf-8")
    for language, backend in [
        ("hlsl", "directx"),
        ("glsl", "opengl"),
        ("spirv", "vulkan"),
    ]:
        code = crosstl.translate(str(path), backend=backend, format_output=False)
        if language == "hlsl":
            assert f"Texture2D<{kind}4> tex" in code
        elif language == "glsl":
            assert f"{prefix}sampler2D tex" in code
        else:
            assert code.count("OpTypeImage ") == 1
        if validators.available(language):
            result = validators.validate(language, code)
            assert result.accepted, result.log


def test_permuted_parameters_and_a_helper_that_only_queries_size():
    crossgl = generate_crossgl("""
        typedef image2d_t Picture;
        int width(Picture t) { return get_image_width(t); }
        int4 get(Picture src, image2d_t other) {
            int2 p = (int2)(width(src) - 1, 0);
            return read_imagei(src, p) + convert_int4(read_imageui(other, p));
        }
        int4 mid(image2d_t a, image2d_t b) { return get(b, a); }
        kernel void k(global int4 *outp, image2d_t tex, image2d_t alt) {
            outp[0] = mid(alt, tex);
        }
    """)
    assert "width(itexture2D t)" in crossgl
    assert "get(itexture2D src, utexture2D other)" in crossgl
    assert "mid(utexture2D a, itexture2D b)" in crossgl
    assert "itexture2D tex" in crossgl
    assert "utexture2D alt" in crossgl


@pytest.mark.parametrize("other", ["other(tex)", "read_imagef(tex, (int2)(0))"])
def test_conflicting_image_reads_are_refused(other):
    source = (
        "uint4 other(image2d_t u) { return read_imageui(u, (int2)(0)); }\n"
        + _source("int")
    )
    source = source.replace("get(tex);", f"get(tex); {other};")
    with pytest.raises(
        OpenCLImageReadUnsupportedError, match="more than one element type"
    ):
        generate_crossgl(source)


def test_integer_writes_in_helpers_are_still_refused_with_an_integer_read():
    source = _source("int").replace("global int4 *outp,", "write_only image2d_t dst,")
    source = source.replace("outp[0] = get(tex);", "put(dst, get(tex));")
    source = (
        "void put(write_only image2d_t t, int4 x) { write_imagei(t, (int2)(0), x); }\n"
        + source
    )
    with pytest.raises(OpenCLImageWriteUnsupportedError, match="helper function put"):
        generate_crossgl(source)


def test_reusing_a_converter_drops_old_integer_types_and_skips_unneeded_scans(
    monkeypatch,
):
    converter = OpenCLToCrossGLConverter()

    def convert(source):
        return converter.generate(OpenCLParser(OpenCLLexer(source).tokenize()).parse())

    assert "itexture2D tex" in convert(_source("int"))

    def unexpected(*args):
        pytest.fail("no integer image to follow")

    monkeypatch.setattr(converter, "_link_image_parameters", unexpected)
    text = convert(
        _source("int").replace("int4", "float4").replace("read_imagei", "read_imagef")
    )
    assert "get(texture2D t)" in text and "texture2D tex" in text
    assert "itexture2D" not in text
    assert "outp[0] = 1" in convert("kernel void k(global int *outp) { outp[0] = 1; }")
