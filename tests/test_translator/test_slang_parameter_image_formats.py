"""An entry parameter has both a Slang texel type and a storage image format."""

import re
import shutil
import subprocess

import pytest

import crosstl

IMAGE = """shader S {
    compute {
        void main(uimage2D img @format(rgba8ui)) {
            imageStore(img, ivec2(0), uvec4(7u, 11u, 13u, 17u));
        }
    }
}
"""


def _translate(tmp_path, source, suffix="cgl"):
    path = tmp_path / f"store.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang", format_output=False)


@pytest.mark.parametrize("suffix, api", [("cu", "cuda"), ("hip", "hip")])
def test_surface_store_preserves_the_packed_texel_size(tmp_path, suffix, api):
    source = f"""extern "C" __global__ void store({api}SurfaceObject_t img) {{
        surf2Dwrite(make_uchar4(7, 11, 13, 17), img, 0, 0);
    }}
    """
    code = _translate(tmp_path, source, suffix)
    assert 'void store([format("rgba8ui")] RWTexture2D<uint4> img)' in code
    assert "img[int2(0, 0)]" in code


def test_only_the_numbered_parameter_moves_to_module_scope(tmp_path):
    bound = _translate(
        tmp_path, IMAGE.replace("@format(rgba8ui)", "@rgba8ui @binding(3)")
    )
    assert (
        '[[vk::binding(3, 0)]] [format("rgba8ui")] RWTexture2D<uint4> img : register(u3);'
        in bound
    )
    assert bound.count("[format(") == 1
    plain = _translate(tmp_path, IMAGE.replace(" @format(rgba8ui)", ""))
    assert "void main(RWTexture2D<uint4> img)" in plain
    assert "[format(" not in plain


@pytest.mark.skipif(
    not (shutil.which("slangc") and shutil.which("spirv-dis")),
    reason="requires slangc and spirv-dis",
)
@pytest.mark.parametrize("binding", ["", " @binding(3)"])
def test_slangc_writes_the_exact_storage_format(tmp_path, binding):
    code = _translate(
        tmp_path, IMAGE.replace("@format(rgba8ui)", "@format(rgba8ui)" + binding)
    )
    source, binary = tmp_path / "store.slang", tmp_path / "store.spv"
    source.write_text(code, encoding="utf-8")
    subprocess.run(
        ["slangc", str(source), "-target", "spirv", "-o", str(binary)], check=True
    )
    assembly = subprocess.check_output(["spirv-dis", str(binary)], text=True)
    assert re.findall(r"OpTypeImage .* 2 (\w+)", assembly) == ["Rgba8ui"]
