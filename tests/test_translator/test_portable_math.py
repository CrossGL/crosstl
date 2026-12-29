"""CrossGL ``sinpi``, ``cospi``, ``fdim``, ``nextafter``, ``ilogb`` and ``copysign`` on targets that lack them.

See :mod:`crosstl.translator.semantics.portable_math`. The helpers' CrossGL text is evaluated over binary32 operands
by :mod:`tests.conformance.portable_math_eval`; ``x_portable_pi``, ``x_portable_pairs`` and ``x_portable_ilogb``
execute the translated helpers on the conformance runtimes.
"""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import portable_math as P
from tests.conformance import portable_math_eval as E
from tests.conformance.portable_math_cases import pi_inputs, pi_reference
from tests.test_translator.test_memory_views import _results

PROBE = """shader Probe {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer int* iout;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = fin[i];
            float y = fin[i + 1u];
            vec3 a = vec3(x, y, x);
            vec3 b = vec3(y, x, y);
            BODY
        }
    }
}
"""

ALL_CALLS = """
            outp[i] = sinpi(x) + cospi(x) + tanpi(x) + fdim(x, y) + nextafter(x, y) + copysign(x, y);
            vec3 c = sinpi(a) + cospi(a) + tanpi(a) + fdim(a, b) + nextafter(a, b) + copysign(a, b);
            ivec3 e = ilogb(a);
            iout[i] = ilogb(x) + e.y;
            outp[i + 1u] = c.z;
"""

LOWERING_TARGETS = {
    "opengl": {"sinpi", "cospi", "fdim", "nextafter", "ilogb"},
    "directx": {"sinpi", "cospi", "fdim", "nextafter", "ilogb"},
    "vulkan": set(P.FUNCTIONS),
    "wgsl": set(P.FUNCTIONS),
    "rust": {"sinpi", "cospi", "fdim", "nextafter", "ilogb"},
    "mojo": {"sinpi", "cospi", "fdim", "ilogb"},
}


def _translate(tmp_path, body, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(PROBE.replace("BODY", body))
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize("backend", sorted(LOWERING_TARGETS))
def test_targets_without_the_functions_call_helpers(tmp_path, backend):
    code = _translate(tmp_path, ALL_CALLS, backend)
    if backend == "vulkan":
        # The SPIR-V module names no functions; spirv-val checks it below.
        return
    lowered = LOWERING_TARGETS[backend]
    for name in P.FUNCTIONS:
        assert (P.PREFIX + name in code) == (name in lowered), name
    assert f"{P.PREFIX}ilogb_v3" in code


def test_slang_lowers_ilogb_and_the_pi_functions_it_defines_differently(tmp_path):
    body = """
            outp[i] = fdim(x, y) + nextafter(x, y) + copysign(x, y);
            vec3 c = fdim(a, b) + nextafter(a, b) + copysign(a, b);
            ivec3 e = ilogb(a);
            iout[i] = ilogb(x) + e.y;
            outp[i + 1u] = c.z;
"""
    code = _translate(tmp_path, body, "slang")
    for name in P.FUNCTIONS:
        assert (P.PREFIX + name in code) == (name == "ilogb"), name
    # Slang computes its own sinpi and cospi as sin(pi * x) and cos(pi * x) outside Metal, which is not exact at
    # integers and half-integers, so its output defines them.
    for name in ("sinpi", "cospi"):
        code = _translate(tmp_path, f"outp[i] = {name}(x);", "slang")
        assert f"cgl_rule_builtin_{name}_f32(x)" in code
    # A program read from Slang keeps Slang's own.
    path = tmp_path / "probe.slang"
    path.write_text("""RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)] void main() { o[0] = sinpi(o[0]) + cospi(o[1]); }
""")
    code = crosstl.translate(str(path), backend="slang")
    assert (
        "sin(3.14159274 * o[0]) + cos(3.14159274 * o[1])" in code
        and "cgl_rule_" not in code
    )


def test_metal_keeps_native_calls_except_binary32_ilogb(tmp_path):
    code = _translate(tmp_path, ALL_CALLS, "metal")
    for name in P.FUNCTIONS:
        native = name != "ilogb"
        assert bool(re.search(rf"\b{name}\(", code)) == native, name
        assert (P.helper_name(name, ("f", 32)) + "(" in code) != native, name
    assert f"{P.PREFIX}ilogb_v3" in code
    for name in ("sinpi", "cospi"):
        assert P.signed_zero_name(name, ("f", 32)) in code
        assert f"metal::precise::{name}(" in code
    assert "math_mode(" not in code
    assert "metal::precise::tanpi" not in code


@pytest.mark.parametrize("name, channel", [("sinpi", 0), ("cospi", 2)])
def test_metal_pi_zero_repair_preserves_every_nonzero_word(name, channel):
    # Exercise the parsed helper on the conformance inputs. Give every native
    # zero the opposite sign, including both signs of the sine at integers.
    x = pi_inputs()
    reference = pi_reference(x)[channel::4]
    native = reference.copy()
    native[native == 0] *= -1

    class NativePi(E.PortableEvaluator):
        def builtin(self, operation, arguments):
            if operation == name:
                (operand,) = arguments
                np.testing.assert_array_equal(
                    operand.view(np.uint32), x.view(np.uint32)
                )
                return native
            return super().builtin(operation, arguments)

    function = P._parsed(("signed", name, ("f", 32)), False)
    result = NativePi([function]).call(function.name, [x], np.ones(x.shape, bool))
    np.testing.assert_array_equal(result.view(np.uint32), reference.view(np.uint32))


def test_metal_pi_read_once_and_keep_native_half(tmp_path):
    code = _translate(
        tmp_path,
        "uint j = i; outp[i] = sinpi(fin[j++]) + float(cospi(half(y)));",
        "metal",
    )
    assert code.count("j++") == 1
    assert "metal::precise::sinpi(" in code
    assert "metal::precise::cospi(" not in code
    assert "cospi(" in code


@pytest.mark.parametrize("mode", ["fast", "precise"])
def test_metal_qualified_pi_calls_survive_saved_crossgl(tmp_path, mode):
    path = tmp_path / "source.metal"
    path.write_text(f"""#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* outp [[buffer(0)]]) {{
    float x = outp[0];
    outp[1] = metal::{mode}::sinpi(x);
    outp[2] = {mode}::cospi(float2(x)).y;
}}
""")
    saved = tmp_path / "saved.cgl"
    saved.write_text(crosstl.translate(str(path), backend="cgl", format_output=False))
    for source in (path, saved):
        metal = crosstl.translate(str(source), backend="metal", format_output=False)
        assert f"metal::{mode}::sinpi(x)" in metal
        assert f"metal::{mode}::cospi(float2(x))" in metal
        assert "cgl_rule_pm_signed_" not in metal


@pytest.mark.parametrize("name", ["sinpi", "cospi"])
def test_metal_keeps_user_defined_pi_functions(tmp_path, name):
    source = PROBE.replace(
        "compute {", f"float {name}(float v) {{ return v + 7.0; }} compute {{"
    ).replace("BODY", f"outp[i] = {name}(x);")
    path = tmp_path / "own.cgl"
    path.write_text(source)
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "v + 7.0" in metal
    assert "cgl_rule_pm_signed_" not in metal
    assert f"metal::precise::{name}" not in metal


def test_metal_binary32_ilogb_reads_bits_once_and_keeps_half_native(tmp_path):
    code = _translate(
        tmp_path,
        "uint j = i; iout[i] = ilogb(fin[j++]); iout[i + 1u] = ilogb(half(y));",
        "metal",
    )
    assert "as_type<uint>(" in code
    assert code.count("j++") == 1
    assert re.search(rf"{P.PREFIX}ilogb\(fin\[j\+\+\]\)", code)
    assert "ilogb(half(y))" in code


def test_metal_keeps_a_user_defined_ilogb(tmp_path):
    source = PROBE.replace(
        "compute {", "int ilogb(float value) { return 37; } compute {"
    )
    path = tmp_path / "user.cgl"
    path.write_text(source.replace("BODY", "iout[i] = ilogb(x);"))
    code = crosstl.translate(str(path), backend="metal")
    assert "return 37;" in code and P.PREFIX + "ilogb" not in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_cuda_and_hip_keep_their_library_calls(tmp_path, backend):
    code = _translate(tmp_path, ALL_CALLS, backend)
    assert "cgl_rule_builtin_tanpi_f32(" in code
    for name in ("fdim", "nextafter", "ilogb", "copysign"):
        # The generator writes a vector call per component with the library's scalar function; no lift is added.
        assert P.native_lift_name(name, ("f", 32), 3) not in code, name
        assert f"cgl_float3_{name}(" in code, name
    assert f"{P.PREFIX}fdim(" not in code


def test_pi_polynomials_keep_their_rounding_steps(tmp_path):
    body = "outp[i] = cospi(x);"
    glsl = _translate(tmp_path, body, "opengl")
    for name in ("sin_kernel", "cos_kernel"):
        definition = glsl.rsplit(P.PREFIX + name + "(float ", 1)[1].split("}", 1)[0]
        assert "precise float " + P.PREFIX + "v_tail" in definition

    assembly = _translate(tmp_path, body, "vulkan")
    protected = set(re.findall(r"OpDecorate (%\w+) NoContraction", assembly))
    # Both polynomials are straight-line functions. The reduction and
    # entry point call them and need no blanket restriction of their own.
    polynomials = [
        fn
        for fn in re.findall(r"OpFunction .*?OpFunctionEnd", assembly, re.S)
        if "OpFMul" in fn and "OpFunctionCall" not in fn
    ]
    assert len(polynomials) == 2
    for fn in polynomials:
        operations = set(re.findall(r"(%\w+) = OpF(?:Add|Sub|Mul) ", fn))
        assert operations and operations <= protected


def test_glsl_helpers_compile(tmp_path):
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "probe.comp"
    shader.write_text(_translate(tmp_path, ALL_CALLS, "opengl"))
    result = subprocess.run(
        ["glslangValidator", "-S", "comp", str(shader)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_spirv_helpers_validate(tmp_path):
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("SPIRV-Tools is not installed")
    source = tmp_path / "probe.spvasm"
    source.write_text(_translate(tmp_path, ALL_CALLS, "vulkan"))
    binary = tmp_path / "probe.spv"
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(source), "-o", str(binary)],
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_wgsl_helpers_validate(tmp_path):
    if shutil.which("naga") is None:
        pytest.skip("naga is not installed")
    shader = tmp_path / "probe.wgsl"
    shader.write_text(_translate(tmp_path, ALL_CALLS, "wgsl"))
    result = subprocess.run(["naga", str(shader)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_half_operands_compute_in_float(tmp_path):
    body = "half h = half(x); f16vec2 v = f16vec2(h, h); outp[i] = float(sinpi(h) + fdim(v, v).y + copysign(h, h)); iout[i] = ilogb(h);"
    code = _translate(tmp_path, body, "directx")
    for name in ("sinpi", "fdim", "copysign", "ilogb"):
        assert f"{P.PREFIX}{name}_half" in code
    assert f"{P.PREFIX}fdim_half_v2" in code


@pytest.mark.parametrize("name", ["fdim", "copysign", "nextafter"])
def test_functions_of_doubles_have_a_helper(tmp_path, name):
    body = f"outp[i] = float({name}(double(x), double(y)));"
    code = _translate(tmp_path, body, "directx")
    assert f"{P.PREFIX}{name}_double" in code


def test_source_environment_constants_are_binary32_operands(tmp_path):
    # INFINITY is a binary32 constant, so nextafter(x, INFINITY) takes the float helper.
    code = _translate(tmp_path, "outp[i] = nextafter(x, INFINITY);", "opengl")
    assert re.search(rf"{P.PREFIX}nextafter\w*\(x, ", code)
    assert "INFINITY" not in code


def test_a_native_function_of_any_operand_needs_no_operand_types():
    # Mojo's std.math nextafter takes every operand type, so an operand CrossGL cannot type is left to it; a target
    # whose call needs a helper refuses the same call.
    source = PROBE.replace("BODY", "outp[i] = nextafter(x, unknownOperand);")
    program = Parser(Lexer(source).get_tokens()).parse()
    assert P.lower_portable_math(program, "mojo") == 0
    program = Parser(Lexer(source).get_tokens()).parse()
    with pytest.raises(P.PortableMathError, match="cannot be determined"):
        P.lower_portable_math(program, "opengl")


@pytest.mark.parametrize(
    "body, message",
    [
        ("outp[i] = float(nextafter(half(x), half(y)));", "nextafter of 16-bit"),
        ("outp[i] = sinpi(i);", "floating-point operands"),
    ],
)
def test_calls_without_a_helper_are_refused(tmp_path, body, message):
    with pytest.raises(P.PortableMathError) as raised:
        _translate(tmp_path, body, "vulkan")
    assert message in str(raised.value)
    assert raised.value.code == "project.translate.portable-math-unsupported"


def test_a_program_function_with_the_name_is_kept(tmp_path):
    source = PROBE.replace(
        "    compute {",
        "    float fdim(float a, float b) { return a + b; }\n    compute {",
    ).replace("BODY", "outp[i] = fdim(x, y);")
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="opengl")
    assert P.PREFIX not in code


def test_reserved_names_are_refused(tmp_path):
    source = PROBE.replace(
        "    compute {",
        f"    float {P.PREFIX}fdim(float a) {{ return a; }}\n    compute {{",
    ).replace("BODY", "outp[i] = fdim(x, y);")
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    with pytest.raises(P.PortableMathError, match="reserved"):
        crosstl.translate(str(path), backend="opengl")


def test_a_target_can_register_native_functions(tmp_path):
    saved = P.native_portable_math("wgsl")
    try:
        P.register_native_portable_math("wgsl", ["copysign"], [("f", 32)])
        assert P.native_portable_math("wgsl")["copysign"] == frozenset({("f", 32)})
        with pytest.raises(AssertionError):
            P.register_native_portable_math("wgsl", ["sin"])
    finally:
        P._NATIVE["wgsl"] = saved


# The helpers' own text, evaluated in binary32.


def test_pi_helpers_are_within_one_ulp_and_exact_at_special_values():
    bits = E.stratified_bits(64, seed=5)
    for name in ("sinpi", "cospi"):
        error, pattern, exact = E.pi_check(name, bits)
        assert exact, name
        assert error < 1.0, (name, error, hex(pattern))


def test_tanpi_has_signed_zeros_and_infinities_and_the_quotient_elsewhere(tmp_path):
    x = [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 0.25, 8388608.0]
    x = np.array(x + np.linspace(-3.31, 3.32, 118).tolist(), np.float32)
    source = f"""shader Tangents {{
    compute {{
        layout(local_size_x = 1) in;
        buffer float* x;
        void main() {{ for (int i = 0; i < {len(x)}; i++) {{ x[i] = tanpi(x[i]); }} }}
    }}
}}
"""
    ((*words,),) = _results(
        tmp_path, "vulkan", source, ".cgl", [x.view(np.uint32).tolist()]
    )
    result = np.array(words, np.uint32).view(np.float32)
    inf = float("inf")
    assert result[:8].tolist() == [0, 0, 0, 0, 0, inf, -inf, -inf]
    assert result[9] == 0
    assert np.signbit(result[:5]).tolist() == [False, True, True, False, False]
    x, result = np.append(x[10:], x[8]), np.append(result[10:], result[8])
    reference = E.pi_reference(x, True) / E.pi_reference(x, False)
    assert np.max(E.ulp_error(result, reference)) < 4.0


def test_pi_helpers_at_integers_and_half_integers():
    x = np.array(
        [0.0, -0.0, 1.0, -1.0, 2.0, -3.0, 0.5, -0.5, 1.5, 2.5, 8388609.0, 16777216.0],
        np.float32,
    )
    sine = E.evaluate("sinpi", x)
    cosine = E.evaluate("cospi", x)
    assert sine.tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -1.0,
        -1.0,
        1.0,
        0.0,
        0.0,
    ]
    assert np.signbit(sine).tolist() == [False, True, False, True, False, True] + [
        False,
        True,
        True,
        False,
    ] + [False, False]
    assert cosine.tolist() == [
        1.0,
        1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        1.0,
    ]
    assert not np.signbit(cosine[6:10]).any()


def _pairs(count=4096, seed=3):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2**32, (count, 2), dtype=np.uint64).astype(np.uint32)
    special = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x7F7FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0x3F800000,
        ],
        np.uint32,
    )
    grid = np.stack(np.meshgrid(special, special), axis=-1).reshape(-1, 2)
    near = np.stack([bits[:, 0], bits[:, 0] ^ np.uint32(1)], axis=-1)
    both = np.concatenate([grid, bits, near]).view(np.float32)
    return both[:, 0].copy(), both[:, 1].copy()


def _same_bits(got, want):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    return bool(
        np.all(
            (got.view(np.uint32) == want.view(np.uint32))
            | (np.isnan(got) & np.isnan(want))
        )
    )


def test_nextafter_copysign_and_fdim_are_exact():
    x, y = _pairs()
    with np.errstate(over="ignore", invalid="ignore"):
        assert _same_bits(E.evaluate("nextafter", x, y), np.nextafter(x, y))
        assert _same_bits(E.evaluate("copysign", x, y), np.copysign(x, y))
        fdim = np.where(
            np.isnan(x) | np.isnan(y), np.nan, np.where(x > y, x - y, 0.0)
        ).astype(np.float32)
        assert _same_bits(E.evaluate("fdim", x, y), fdim)


def test_ilogb_is_exact():
    bits = np.concatenate(
        [E.stratified_bits(16, seed=7), np.arange(0, 1 << 16, dtype=np.uint32)]
    )
    x = bits.view(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        exponent = np.frexp(x.astype(np.float64))[1] - 1
    want = np.where(
        np.isnan(x) | (x == 0), -(2**31), np.where(np.isinf(x), 2**31 - 1, exponent)
    ).astype(np.int32)
    assert np.array_equal(E.evaluate("ilogb", x), want)
