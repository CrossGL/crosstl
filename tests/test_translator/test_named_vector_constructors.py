"""A vector constructor that names its element type is the constructor of that type."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
shader P {
    compute {
        layout(local_size_x = 1) in;
        buffer float* outp;
        void main() {
            vec2<float> a = vec2<float>(outp[1]);
            vec3<int> b = vec3<int>(1);
            vec2<uint> c = vec2<uint>(2u);
            outp[0] = a.x + float(b.y) + float(c.x);
        }
    }
}
"""


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "slang", "opencl", "hlsl", "glsl", "wgsl", "spirv"]
)
def test_it_compiles(tmp_path, target):
    path = tmp_path / "named.cgl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target != "wgsl":
        assert "vec2<" not in code and "vec3<" not in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
