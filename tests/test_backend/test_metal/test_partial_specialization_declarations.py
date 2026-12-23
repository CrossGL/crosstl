"""A partial struct specialization is not declared in the imported CrossGL.

``template <typename T> struct Limits<complex_t<T>>`` (MLX ``utils.h``) has no CrossGL form: a CrossGL generic is
never selected by matching a pattern, so the import used to write it as a generic struct under a mangled name,
``Limits_u3ccomplex_t_u3cT_u3e_u3e``, whose dependent static initializer ``complex_t<T>(...)`` became a call of the
undeclared function ``complex_t_u3cT_u3e``. A program that also calls ``max`` keeps the static member ``max`` of
that struct alive, so SPIR-V output refused every MLX kernel that includes ``utils.h``. Each use of the partial
specialization is materialized from its declaration as a concrete struct, so the generic declaration is dropped.
"""

import shutil
import subprocess

import pytest

import crosstl
from tests.metal_compute_dispatch import dispatch_word_buffer

REQUIRE_ENV = "CROSSTL_REQUIRE_METAL_PARTIAL_SPECIALIZATION_EXECUTION"

SOURCE = """#include <metal_stdlib>
using namespace metal;

template <typename T>
struct cpx {
  T re;
  T im;
  constexpr cpx(T a, T b) thread : re(a), im(b) {}
};

template <typename U>
struct Lim {
  static constant constexpr U max = U(-1);
};

template <typename T>
struct Lim<cpx<T>> {
  inline static constexpr constant cpx<T> max =
      cpx<T>(-metal::numeric_limits<T>::infinity(), T(3));
};

kernel void k(device int* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  cpx<float> c = Lim<cpx<float>>::max;
  out[0] = isinf(c.re) && c.re < 0.0f ? 7 : 0;
  out[1] = int(c.im);
  out[2] = int(Lim<float>::max);
  out[3] = max(Lim<int>::max, int(i));
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "unit.metal"
    path.write_text(SOURCE)
    return crosstl.translate(
        str(path), backend=backend, format_output=False, source_backend="metal"
    )


def test_the_crossgl_import_declares_no_partial_specialization(tmp_path):
    crossgl = _translate(tmp_path, "cgl")

    assert "_u3c" not in crossgl
    assert "generic<T> struct Lim" not in crossgl


def test_spirv_output_validates(tmp_path):
    # On main this refused: function 'cpx_u3cT_u3e' is not declared.
    code = _translate(tmp_path, "vulkan")

    assert "u3c" not in code
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("spirv-as and spirv-val are not installed")
    (tmp_path / "unit.spvasm").write_text(code)
    binary = str(tmp_path / "unit.spv")
    for command in (
        ["spirv-as", "--target-env", "vulkan1.0", str(tmp_path / "unit.spvasm")]
        + ["-o", binary],
        ["spirv-val", "--target-env", "vulkan1.0", binary],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_other_targets_translate_without_the_mangled_struct(tmp_path, backend):
    code = _translate(tmp_path, backend)

    assert "u3c" not in code


def test_metal_round_trip_computes_what_the_source_computes(tmp_path):
    native_dir = tmp_path / "native"
    translated_dir = tmp_path / "translated"
    native_dir.mkdir()
    translated_dir.mkdir()
    metal = _translate(tmp_path, "metal")

    expected = dispatch_word_buffer(SOURCE, native_dir, [0, 0, 0, 0], REQUIRE_ENV)
    assert expected == [7, 3, -1, 0]
    assert dispatch_word_buffer(metal, translated_dir, [0, 0, 0, 0], REQUIRE_ENV) == (
        expected
    )
