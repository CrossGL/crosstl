"""Slang core values from CrossGL output, including all members and a nonempty string."""

import pytest

from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError
from crosstl.translator.semantics.declared_types import UndeclaredTypeError
from tests.test_translator.test_memory_views import _results, _translate


def _shader(body, helpers=""):
    return f"""shader Probe {{
        {helpers}
        compute {{
            buffer uint* words;
            void main() {{ {body} }}
        }}
    }}"""


_SOURCE = _shader(r"""
    uint index = 0u;
    Tuple<vec2, int> left = Tuple<vec2, int>(vec2(1.0, 9.0), -2);
    Tuple<uint, uint> right = makeTuple(words[index++], words[1]);
    Tuple<uint, uint> copy = Tuple<uint, uint>(right);
    Tuple<vec2, int, uint, uint> joined = concat(left, copy);
    words[2] = uint(joined._0.y);
    words[3] = uint(joined._1);
    words[4] = joined._2;
    words[5] = joined._3;
    words[6] = index;
    words[7] = uint(getStringHash("line\n\t\\ok"));
""")


def test_slang_maps_tuple_arguments_and_keeps_literal_escapes(tmp_path):
    code = _translate(tmp_path, _SOURCE, "slang", ".cgl")
    assert "Tuple<float2, int> left = Tuple<float2, int>(float2(1.0, 9.0), -2)" in code
    assert "Tuple<float2, int, uint, uint> joined = concat(left, copy)" in code
    assert code.count("index++") == 1
    assert r'getStringHash("line\n\t\\ok")' in code


def test_slang_tuple_values_reach_the_device(tmp_path):
    inputs = [0xFEDCBA98, 17]
    (words,) = _results(tmp_path, "slang", _SOURCE, ".cgl", [inputs + [0] * 6])
    # The hash is the constant in slangc's SPIR-V for the same escaped string.
    assert words == inputs + [9, 0xFFFFFFFE, *inputs, 1, 784901093]


@pytest.mark.parametrize(
    "expr,reason",
    [
        ("getStringHash(words[0])", "string literal"),
        ("getStringHash()", "string literal"),
        ("concat(makeTuple(1))", "two tuples"),
        ("concat(1, 2)", "two tuples"),
        ("Tuple(1)", "one value per member"),
        ("Tuple<int, int>(1)", "one value per member"),
    ],
)
def test_malformed_slang_value_calls_are_refused(tmp_path, expr, reason):
    with pytest.raises(SlangLoweringRefused, match=reason):
        _translate(tmp_path, _shader(f"{expr};"), "slang", ".cgl")


@pytest.mark.parametrize("name", ["getStringHash", "makeTuple", "concat"])
def test_slang_only_names_respect_user_declarations(tmp_path, name):
    body = f"words[0] = {name}(words[0]);"
    with pytest.raises(UndeclaredFunctionError, match=name):
        _translate(tmp_path, _shader(body), "directx", ".cgl")
    user = _shader(body, f"uint {name}(uint v) {{ return v + 1u; }}")
    code = _translate(tmp_path, user, "slang", ".cgl")
    assert f"uint {name}(uint v)" in code
    assert f"{name}(words[0])" in code


def test_a_tuple_constructor_checks_its_element_type(tmp_path):
    code = _shader("words[0] = Tuple<Missing>(1u)._0;")
    with pytest.raises(UndeclaredTypeError, match="Missing"):
        _translate(tmp_path, code, "slang", ".cgl")


def test_tuple_values_can_be_composed_without_duplicate_evaluation(tmp_path):
    code = _shader("""
        uint i = 0u;
        Tuple<uint, uint> pair = concat(makeTuple(words[i++]), makeTuple(words[1]));
        words[2] = pair._1;
    """)
    result = _translate(tmp_path, code, "slang", ".cgl")
    assert result.count("i++") == 1
    assert result.count("makeTuple(") == 2
    assert result.count("concat(") == 1
