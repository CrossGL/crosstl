"""File-scope names, enumerators and constant array sizes of HLSL input."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import DirectXImportRefused

SOURCE = """
RWStructuredBuffer<float> values : register(u0);
static int n = 3;
static const uint COUNT = 3;
static const int HALF = -7 / 2;
static const float TABLE[COUNT + 1] = {1, 2, 3, 4};
enum Mode { Off, On = COUNT + 2, Auto };
enum class Flags : uint { X = 1, Y = 2, Both = X | Y, Wide = (Both + 1) * Flags::Y };
int twice(int k) { return k * 2; }
float area(float a) { return a * 2; }

int hidden(int n) { return n + ::n; }
int nested() { int n = 4; ::n += 1; n += ::n; return n; }
struct Shape {
    float n;
    float area(float k) { return ::area(k) + n; }
};

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = values[id.x];
    int twice = 5;
    float r = ::twice(twice) + hidden(2) + nested();
    for (int hidden = 0; hidden < 2; hidden++) r += ::hidden(hidden);
    Shape shape = {x};
    r += shape.area(3);
    Flags flags = Flags::Both;
    r += (uint)flags + (uint)Flags::Wide + Auto;
    float list[COUNT] = {x, 2, 3};
    float more[COUNT * 2 - 1] = {1, 2, 3, 4, x};
    float few[HALF + 5] = {x, 1};
    values[id.x] = r + list[1] + more[4] + few[1] + HALF + TABLE[COUNT];
}
"""


def _translate(tmp_path, backend, source=SOURCE):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_a_local_gives_up_the_name_of_the_file_scope_variable(tmp_path):
    text = _translate(tmp_path, "cgl")
    assert "int hidden(int n_local) {\n        return n_local + n;" in text
    assert "int n_local = 4;\n        n += 1;\n        n_local += n;" in text
    assert "twice(twice_local)" in text
    assert "hidden_local < 2" in text and "hidden(hidden_local)" in text


def test_a_member_keeps_its_name(tmp_path):
    text = _translate(tmp_path, "cgl")
    assert "float area_global(float a)" in text
    assert "area_global(k)" in text


def test_a_resource_behind_a_member_name_is_refused(tmp_path):
    source = """
    RWStructuredBuffer<float> values : register(u0);
    struct S { float values; float f() { return ::values[0] + values; } };
    [numthreads(1, 1, 1)]
    void main() { S s = {1}; values[0] = s.f(); }
    """
    with pytest.raises(DirectXImportRefused, match="::values"):
        _translate(tmp_path, "cgl", source)


def test_computed_enumerators_and_array_sizes_are_numbers(tmp_path):
    text = _translate(tmp_path, "cgl")
    assert "On = 5," in text
    assert "Both = 3," in text
    assert "Wide = 8," in text
    assert "TABLE[4] =" in text
    assert "float list[3] =" in text
    assert "float more[5] =" in text
    assert "float few[2] =" in text


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_output_compiles(tmp_path, backend):
    text = _translate(tmp_path, backend)
    tool, name, options = {
        "directx": ("dxc", "out.hlsl", ["-T", "cs_6_6", "-E", "CSMain"]),
        "opengl": ("glslangValidator", "out.comp", ["-S", "comp"]),
        "vulkan": ("spirv-as", "out.spvasm", ["-o", str(tmp_path / "out.spv")]),
    }[backend]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / name
    output.write_text(text)
    result = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + text
