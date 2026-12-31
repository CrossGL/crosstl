"""A call with explicit generic arguments fills in defaulted parameters.

``scale<float>(x)`` for ``scale<T>(T v, float k = 2.0)`` used to be written
as ``scale_float(x)`` -- a call to the two-parameter specialization with one
argument, which Metal, DXC, glslang, slangc and the CUDA/HIP device compilers
reject, which SPIR-V output wrote with a mismatched ``OpFunctionCall``
argument count, and which WGSL output refused outright. CUDA and HIP output
kept the call verbatim as ``scale<float>(x)``. The inferred call ``scale(x)``
already became ``scale_float(x, 2.0)`` because default arguments are lowered
centrally; that lowering looked the callee up by its full spelled name, so a
name carrying explicit generic arguments never matched a definition.
"""

import re

import pytest

import crosstl

C_STYLE_TARGETS = ["directx", "opengl", "metal", "cuda", "hip", "slang", "mojo"]

PROGRAM = """
shader P {
    buffer float* outp;
    T scale<T>(T v, float k = 2.0) { return v * T(k); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = scale<float>(x) + scale<float>(x, 3.0);
        }
    }
}
"""

MULTIPLE_DEFAULTS = """
shader P {
    buffer float* outp;
    T scale<T>(T v, float k = 2.0, float m = 3.0) { return v * T(k + m); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = scale<float>(x) + scale<float>(x, 4.0);
        }
    }
}
"""

GENERIC_TYPED_DEFAULT = """
shader P {
    buffer float* outp;
    T scale<T>(T v, T k = T(2.0)) { return v * k; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = scale<float>(x);
        }
    }
}
"""

# The explicit argument count selects the overload: one type argument binds
# the one-parameter generic, two bind the two-parameter generic, and each
# fills in its own default.
GENERIC_OVERLOADS = """
shader P {
    buffer float* outp;
    T f<T>(T v, float k = 2.0) { return v * T(k); }
    T f<T, U>(T v, U u, float k = 5.0) { return v + T(u) * T(k); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = f<float>(x) + f<float, int>(x, 2);
        }
    }
}
"""

# A concrete overload of the same name must not supply the default for an
# explicit generic call, nor block it from being filled.
CONCRETE_BESIDE_GENERIC = """
shader P {
    buffer float* outp;
    float scale(float v, float k = 9.0) { return v * k; }
    T scale<T>(T v, float k = 2.0) { return v * T(k); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = scale<float>(x);
        }
    }
}
"""

# The explicit call inside a generic body names the enclosing parameter.
NESTED_EXPLICIT_CALL = """
shader P {
    buffer float* outp;
    T scale<T>(T v, float k = 2.0) { return v * T(k); }
    T wrap<T>(T v) { return scale<T>(v); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = wrap<float>(x) + wrap(x);
        }
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "program.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def specialized_calls(code, name):
    """Argument lists of calls to a specialization of ``name``, whitespace-tolerant."""
    return re.findall(rf"\b{name}_\w+\s*\(([^()]*)\)", code)


@pytest.mark.parametrize("backend", C_STYLE_TARGETS)
def test_explicit_generic_call_fills_default(tmp_path, backend):
    code = translate(tmp_path, PROGRAM, backend)
    assert "scale<" not in code
    calls = [args for args in specialized_calls(code, "scale") if "x" in args]
    assert any(re.fullmatch(r"x\s*,\s*2\.0f?", args) for args in calls), calls
    assert any(re.fullmatch(r"x\s*,\s*3\.0f?", args) for args in calls), calls


def test_explicit_generic_call_fills_default_in_wgsl(tmp_path):
    code = translate(tmp_path, PROGRAM, "wgsl")
    calls = specialized_calls(code, "scale")
    assert any(re.fullmatch(r"x\s*,\s*2\.0", args) for args in calls), calls
    assert any(re.fullmatch(r"x\s*,\s*3\.0", args) for args in calls), calls


def test_explicit_generic_call_lowers_to_spirv(tmp_path):
    module = translate(tmp_path, PROGRAM, "vulkan")
    # Both calls reach the two-parameter specialization with two arguments;
    # the unfilled call used to pass one argument to a two-parameter function.
    calls = [line.split() for line in module.splitlines() if "OpFunctionCall" in line]
    assert len(calls) == 2
    assert all(len(call) == 7 for call in calls), calls


@pytest.mark.parametrize("backend", C_STYLE_TARGETS)
def test_explicit_generic_call_fills_multiple_defaults(tmp_path, backend):
    code = translate(tmp_path, MULTIPLE_DEFAULTS, backend)
    assert "scale<" not in code
    calls = [args for args in specialized_calls(code, "scale") if "x" in args]
    assert any(
        re.fullmatch(r"x\s*,\s*2\.0f?\s*,\s*3\.0f?", args) for args in calls
    ), calls
    assert any(
        re.fullmatch(r"x\s*,\s*4\.0f?\s*,\s*3\.0f?", args) for args in calls
    ), calls


@pytest.mark.parametrize("backend", ["directx", "opengl", "metal", "cuda", "hip"])
def test_generic_typed_default_is_filled(tmp_path, backend):
    code = translate(tmp_path, GENERIC_TYPED_DEFAULT, backend)
    assert "scale<" not in code
    # The default names the generic parameter (``T(2.0)``); the filled
    # argument must name the explicit type instead.
    assert "T(2.0" not in code
    assert re.search(
        r"\bscale_float\s*\(\s*x\s*,\s*(?:float\s*)?\(\s*2\.0f?\s*\)", code
    )


@pytest.mark.parametrize("backend", ["directx", "opengl", "metal", "cuda", "hip"])
def test_explicit_argument_count_selects_overload_defaults(tmp_path, backend):
    code = translate(tmp_path, GENERIC_OVERLOADS, backend)
    assert "f<" not in code
    calls = [args for args in specialized_calls(code, "f") if "x" in args]
    assert any(re.fullmatch(r"x\s*,\s*2\.0f?", args) for args in calls), calls
    assert any(re.fullmatch(r"x\s*,\s*2\s*,\s*5\.0f?", args) for args in calls), calls


@pytest.mark.parametrize("backend", ["directx", "opengl", "metal", "cuda", "hip"])
def test_concrete_overload_does_not_supply_generic_default(tmp_path, backend):
    code = translate(tmp_path, CONCRETE_BESIDE_GENERIC, backend)
    assert "scale<" not in code
    calls = [args for args in specialized_calls(code, "scale") if "x" in args]
    assert any(re.fullmatch(r"x\s*,\s*2\.0f?", args) for args in calls), calls
    assert not any("9.0" in args for args in calls), calls


@pytest.mark.parametrize("backend", ["directx", "opengl", "metal", "cuda", "hip"])
def test_nested_explicit_call_fills_default(tmp_path, backend):
    code = translate(tmp_path, NESTED_EXPLICIT_CALL, backend)
    assert "scale<" not in code
    calls = [args for args in specialized_calls(code, "scale") if "v" in args]
    assert any(re.fullmatch(r"v\s*,\s*2\.0f?", args) for args in calls), calls
