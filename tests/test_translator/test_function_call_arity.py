"""A call whose argument count no overload of a user function takes is refused on every target (issue #3822).

The generators used to copy ``inc(x, x, x)`` beside ``void inc(inout float value)`` into Metal, HLSL, GLSL, Slang,
WGSL and Mojo output, leave it on the renamed function's old name in CUDA and HIP output, and inline the function
in SPIR-V output with the extra arguments dropped.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen import backend_names
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import WrongArgumentCountError, apply_rule_carrying
from crosstl.translator.semantics.builtin_function_names import BUILTIN_FUNCTION_NAMES
from crosstl.translator.semantics.function_call_arity import (
    CORE_BUILTIN_ARGUMENT_COUNTS,
    wrong_argument_count_calls,
)

# The targets the issue names: Metal, HLSL, GLSL, Slang, CUDA, HIP, WGSL and SPIR-V.
TARGETS = ["metal", "directx", "opengl", "slang", "cuda", "hip", "wgsl", "vulkan"]

WRONG_COUNT = """
shader P {
    buffer float* outp;
    void inc(inout float value) { value = value + 1.0; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            inc(x, x, x);
            outp[i] = x;
        }
    }
}
"""

RIGHT_COUNT = WRONG_COUNT.replace("inc(x, x, x);", "inc(x);")

GENERIC_BESIDE = WRONG_COUNT.replace(
    "void inc(inout float value) { value = value + 1.0; }",
    "void inc(inout float value) { value = value + 1.0; }\n"
    "    void inc<T>(inout T value, T step) { value = value + step; }",
)

GENERIC_ONLY = """
shader P {
    buffer float* outp;
    void inc<T>(inout T value, T step) { value = value + step; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            inc(x);
            outp[i] = x;
        }
    }
}
"""

GENERIC_CALLS = """
shader P {
    buffer float* outp;
    void bump<T>(inout T value, T step) { value = value + step; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            vec2 w = vec2(outp[i]);
            bump(vec2, w, w);
            bump(w, w);
            bump<vec2>(w, w);
            outp[i] = w.x;
        }
    }
}
"""

DEFAULTS_AND_OVERLOADS = """
shader P {
    buffer float* outp;
    float scale(float value, float factor = 2.0) { return value * factor; }
    float pick(float value) { return value; }
    float pick(float value, float other) { return value + other; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = scale(outp[i]) + scale(outp[i], 3.0) + pick(outp[i]) + pick(outp[i], 1.0);
        }
    }
}
"""

BUILTIN_BESIDE = """
shader P {
    buffer float* outp;
    float clamp(float value) { return value; }
    float atan(float value, float other) { return value + other; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            outp[i] = clamp(x, 0.0, 1.0) + clamp(x) + atan(x) + atan(x, x);
        }
    }
}
"""

CONSTRUCTOR_AND_VALUE = """
shader P {
    struct Pair {
        float a;
        float b;
    }
    buffer float* outp;
    float twice(float value) { return value * 2.0; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Pair p = Pair(outp[i], 2.0);
            outp[i] = twice(p.a) + vec2(p.a, p.b).x;
        }
    }
}
"""

METHOD_WRONG_COUNT = """
shader P {
    struct Span {
        float lo;
        float hi;
        void widen(float d) { hi += d; }
    };
    buffer float* outp;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Span s;
            s.lo = 0.0;
            s.hi = outp[i];
            s.widen(1.0, 2.0);
            outp[i] = s.hi;
        }
    }
}
"""

UNCALLED_GENERIC = """
shader P {
    buffer float* outp;
    void inc(inout float value) { value = value + 1.0; }
    T unused<T>(T value) { inc(value, value, value); return value; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = outp[i];
            inc(x);
            outp[i] = x;
        }
    }
}
"""


def _program(source):
    return Parser(Lexer(source).get_tokens()).parse()


def _write(tmp_path, source):
    path = tmp_path / "arity.cgl"
    path.write_text(source)
    return str(path)


def test_wrong_argument_count_is_reported_by_name_and_count():
    calls = wrong_argument_count_calls(_program(WRONG_COUNT))
    assert [(name, count, accepted) for name, count, accepted, *_ in calls] == [
        ("inc", 3, {1})
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_rule_carrying_refuses_a_call_no_overload_takes(target):
    with pytest.raises(WrongArgumentCountError) as raised:
        apply_rule_carrying(_program(WRONG_COUNT), "cgl", target)
    error = raised.value
    assert isinstance(error, TranslationDiagnostic)
    assert error.function_name == "inc"
    assert error.argument_count == 3
    assert error.accepted_argument_counts == (1,)
    assert error.code == "project.translate.wrong-argument-count"
    assert re.search(r"'inc' passes 3 arguments", str(error))


@pytest.mark.parametrize("backend", backend_names())
def test_translation_refuses_a_call_no_overload_takes(tmp_path, backend):
    with pytest.raises(WrongArgumentCountError):
        crosstl.translate(_write(tmp_path, WRONG_COUNT), backend=backend)


@pytest.mark.parametrize("target", TARGETS)
def test_the_right_argument_count_still_translates(tmp_path, target):
    code = crosstl.translate(_write(tmp_path, RIGHT_COUNT), backend=target)
    assert code.strip()
    if target != "vulkan":  # SPIR-V output is assembly and may inline the call.
        assert re.search(r"\binc\s*\(", code)


@pytest.mark.parametrize(
    "source", [GENERIC_BESIDE, GENERIC_ONLY], ids=["generic-beside", "generic-only"]
)
@pytest.mark.parametrize("target", TARGETS)
def test_generic_overloads_do_not_take_the_call_either(source, target):
    with pytest.raises(WrongArgumentCountError) as raised:
        apply_rule_carrying(_program(source), "cgl", target)
    assert raised.value.function_name == "inc"


def test_generic_calls_with_their_counts_are_known():
    assert wrong_argument_count_calls(_program(GENERIC_CALLS)) == []


def test_a_value_named_first_is_not_a_type_argument():
    source = GENERIC_CALLS.replace("bump(vec2, w, w);", "bump(w, w, w);")
    calls = wrong_argument_count_calls(_program(source))
    assert [(name, count) for name, count, *_ in calls] == [("bump", 3)]


def test_defaults_and_overloads_are_known():
    assert wrong_argument_count_calls(_program(DEFAULTS_AND_OVERLOADS)) == []


@pytest.mark.parametrize(
    "call", ["scale()", "scale(x, x, x)", "pick()", "pick(x, x, x)"]
)
def test_counts_outside_defaults_and_overloads_are_refused(call):
    source = DEFAULTS_AND_OVERLOADS.replace(
        "outp[i] = scale(outp[i]) + scale(outp[i], 3.0) + pick(outp[i]) + pick(outp[i], 1.0);",
        f"float x = outp[i];\n            outp[i] = {call};",
    )
    calls = wrong_argument_count_calls(_program(source))
    assert len(calls) == 1


def test_a_count_only_the_builtin_takes_reaches_the_builtin():
    assert wrong_argument_count_calls(_program(BUILTIN_BESIDE)) == []


@pytest.mark.parametrize("target", TARGETS)
def test_builtin_beside_a_user_overload_still_translates(tmp_path, target):
    code = crosstl.translate(_write(tmp_path, BUILTIN_BESIDE), backend=target)
    assert code.strip()


@pytest.mark.parametrize("call", ["clamp(x, x)", "clamp(x, x, x, x)", "atan(x, x, x)"])
def test_a_count_neither_overload_nor_builtin_takes_is_refused(call):
    source = BUILTIN_BESIDE.replace(
        "outp[i] = clamp(x, 0.0, 1.0) + clamp(x) + atan(x) + atan(x, x);",
        f"outp[i] = {call};",
    )
    calls = wrong_argument_count_calls(_program(source))
    assert len(calls) == 1
    name, count, accepted, generic, builtin, _ = calls[0]
    assert builtin is not None and count not in builtin and count not in accepted


def test_constructors_and_declared_calls_are_known():
    assert wrong_argument_count_calls(_program(CONSTRUCTOR_AND_VALUE)) == []


def test_a_method_call_no_overload_takes_is_refused():
    with pytest.raises(WrongArgumentCountError) as raised:
        apply_rule_carrying(_program(METHOD_WRONG_COUNT), "cgl", "metal")
    assert raised.value.function_name == "Span_widen"
    assert raised.value.argument_count == 3


def test_calls_in_a_generic_function_nothing_calls_are_skipped():
    assert wrong_argument_count_calls(_program(UNCALLED_GENERIC), "metal") == []
    # The Rust generator writes even a generic function nothing instantiates, so its body is read there.
    calls = wrong_argument_count_calls(_program(UNCALLED_GENERIC), "rust")
    assert [(name, count) for name, count, *_ in calls] == [("inc", 3)]


STORAGE_BUFFER_HELPER = """
shader P {
    StructuredBuffer<uint> keys @binding(0);
    RWStructuredBuffer<uint> outKeys @binding(1);
    void block_sort(
        StructuredBuffer<uint>& source,
        RWStructuredBuffer<uint>& target,
        uint& block,
        uint index
    ) {
        target.Store(block + index, source.Load(index));
    }
    compute {
        void main() {
            uint staticScratch = 7u;
            uint block = 1u;
            block_sort(keys, outKeys, staticScratch, block, 3u);
        }
    }
}
"""


def test_spirv_storage_buffer_helper_extra_arguments_are_aligned_by_the_inliner():
    # The SPIR-V inliner skips the generated scratch argument; other targets refuse the count.
    assert wrong_argument_count_calls(_program(STORAGE_BUFFER_HELPER), "vulkan") == []
    calls = wrong_argument_count_calls(_program(STORAGE_BUFFER_HELPER), "metal")
    assert [(name, count) for name, count, *_ in calls] == [("block_sort", 5)]


def test_spirv_storage_buffer_helper_fewer_arguments_are_refused():
    source = STORAGE_BUFFER_HELPER.replace(
        "block_sort(keys, outKeys, staticScratch, block, 3u);",
        "block_sort(keys, outKeys, block);",
    )
    calls = wrong_argument_count_calls(_program(source), "vulkan")
    assert [(name, count) for name, count, *_ in calls] == [("block_sort", 3)]


def test_core_builtin_counts_name_builtins():
    assert set(CORE_BUILTIN_ARGUMENT_COUNTS) <= BUILTIN_FUNCTION_NAMES
    assert CORE_BUILTIN_ARGUMENT_COUNTS["clamp"] == {3}
    assert CORE_BUILTIN_ARGUMENT_COUNTS["atan"] == {1, 2}
