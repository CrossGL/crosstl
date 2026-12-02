"""Metal output of matrix ``select`` calls nested in another select or on the right of ``*=`` (issue #5288).

MSL's ``select`` has no matrix overload, so a matrix select becomes ``(c ? t : f)``. That needs the call's matrix
result type: without it an enclosing select kept ``select(...)`` and ``q *= select(...)`` stayed a ``*=``, which
MSL does not define for two matrices. Both were rejected by the Metal compiler.
"""

import re
import shutil
import struct
import subprocess

import pytest

from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser

UNIFORM_SHADER = """
shader M {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* o;
        uniform mat3 m;
        uniform mat3 n;
        uniform float a;
        void main() {
            %s
        }
    }
}
"""

# One thread with a = 0.3: every select picks a known operand, so a dropped or swapped level changes the values.
EXECUTED = """
shader M {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* o;
        void main() {
            float a = 0.3 + float(gl_GlobalInvocationID.x);
            mat3 m = mat3(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0);
            mat3 n = mat3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
            vec3 v = vec3(1.0, 2.0, 3.0);
            vec3 s1 = select(n, select(m, n, a > 0.4), a > 0.25) * v;
            vec3 s2 = select(select(m, n, a > 0.25), m, a > 0.4) * v;
            mat3 q = n;
            q *= select(n, m, a > 0.25);
            o[0] = s1.x; o[1] = s1.y; o[2] = s1.z;
            o[3] = s2.x; o[4] = s2.y; o[5] = s2.z;
            o[6] = q[1].x; o[7] = q[1].y; o[8] = q[1].z;
        }
    }
}
"""

# m * v, n * v and column 1 of n * m for the matrices above (column-major).
EXPECTED = (2.0, 4.0, 6.0, 30.0, 36.0, 42.0, 8.0, 10.0, 12.0)


def _metal(source):
    return MetalCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())


def _metal_compiles(code, tmp_path):
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun is not installed")
    source = tmp_path / "out.metal"
    source.write_text(code, encoding="utf-8")
    completed = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(source), "-o", "/dev/null"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 and "unable to find utility" in completed.stderr:
        pytest.skip("the Metal compiler is not installed")
    assert completed.returncode == 0, completed.stderr


def test_nested_matrix_select_becomes_nested_conditionals(tmp_path):
    code = _metal(
        UNIFORM_SHADER
        % (
            "vec3 v = o[0].xyz;"
            " vec3 s = select(n, select(m, n, a > 0.2), a > 0.5) * v;"
            " o[1] = vec4(s, 1.0);"
        )
    )
    assert "float3 s = (a > 0.5 ? (a > 0.2 ? n : m) : n) * v;" in code
    assert "select(" not in code
    _metal_compiles(code, tmp_path)


def test_compound_product_with_a_matrix_select_is_a_product_assignment(tmp_path):
    code = _metal(
        UNIFORM_SHADER
        % "mat3 q = m; q *= select(n, m, a > 0.5); o[1] = vec4(q[1], 1.0);"
    )
    assert "q = q * (a > 0.5 ? m : n);" in code
    assert "*=" not in code
    _metal_compiles(code, tmp_path)


def test_matrix_select_has_its_value_type():
    code = _metal(
        UNIFORM_SHADER
        % "vec3 c = transpose(select(n, m, a > 0.5))[1]; o[1] = vec4(c, 1.0);"
    )
    assert "float3 c = transpose((a > 0.5 ? m : n))[1];" in code


def test_nested_select_with_a_side_effecting_value_is_refused():
    source = """
    shader M {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer vec4* o;
            uniform mat3 m;
            uniform float a;
            mat3 bump(inout uint calls) {
                calls += 1u;
                return m;
            }
            void main() {
                uint calls = 0u;
                vec3 s = select(m, select(bump(calls), m, a > 0.2), a > 0.5) * o[0].xyz;
                o[1] = vec4(s, float(calls));
            }
        }
    }
    """
    with pytest.raises(ValueError, match="side-effecting") as raised:
        _metal(source)
    assert hasattr(raised.value, "project_diagnostic_code")


def test_matrix_selects_compute_the_crossgl_values_on_the_gpu():
    Metal = pytest.importorskip("Metal")
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    code = _metal(EXECUTED)
    entry = re.search(r"kernel void (\w+)", code).group(1)
    library, error = device.newLibraryWithSource_options_error_(
        code, Metal.MTLCompileOptions.new(), None
    )
    assert library is not None, error
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_(entry), None
    )
    assert pipeline is not None, error
    size = 4 * len(EXPECTED)
    results = device.newBufferWithLength_options_(
        size, Metal.MTLResourceStorageModeShared
    )
    command = device.newCommandQueue().commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(results, 0, 0)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        Metal.MTLSizeMake(1, 1, 1), Metal.MTLSizeMake(1, 1, 1)
    )
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    assert command.error() is None, command.error()
    data = bytes(results.contents().as_buffer(size))
    assert struct.unpack(f"<{len(EXPECTED)}f", data) == EXPECTED
