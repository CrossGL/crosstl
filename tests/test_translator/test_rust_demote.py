"""Fragment demotion keeps the invocation active for derivative and helper-lane operations."""

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from crosstl.translator.semantics import UndeclaredFunctionError

from .test_codegen.test_rust_codegen import assert_generated_rust_smoke_compiles

DEMOTE = "demote_to_helper_invocation();"
FRAGMENT = """
fragment {
    buffer int* outp;
    FragmentOutput main() {
        FragmentOutput result;
        ACTION
        outp[0] = IsHelperLane() ? 1 : 0;
        result.color = vec4(1.0);
        return result;
    }
}
"""
COMPUTE = """
compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    void main() { ACTION }
}
"""


def _translate(tmp_path, stages, action, helper="", target="rust"):
    path = tmp_path / "demote.cgl"
    path.write_text(
        "shader Probe { struct FragmentOutput { vec4 color; };"
        + helper
        + stages.replace("ACTION", action)
        + "}",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_demote_preserves_the_following_helper_test(tmp_path):
    code = _translate(tmp_path, FRAGMENT, DEMOTE)
    assert code.index("spirv_std::arch::demote_to_helper_invocation();") < code.index(
        "spirv_std::arch::is_helper_invocation()"
    )
    assert "arch::kill()" not in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_demote_inside_a_fragment_only_helper(tmp_path):
    code = _translate(
        tmp_path, FRAGMENT, "stepDown();", "void stepDown() { " + DEMOTE + " }"
    )
    assert "spirv_std::arch::demote_to_helper_invocation();" in code


def test_termination_and_user_functions_are_still_distinct(tmp_path):
    discard = _translate(tmp_path, FRAGMENT, "discard;")
    assert "spirv_std::arch::kill();" in discard
    assert "arch::demote_to_helper_invocation" not in discard
    shadow = _translate(
        tmp_path, COMPUTE, DEMOTE, "void demote_to_helper_invocation() {}"
    )
    assert DEMOTE in shadow and "arch::demote_to_helper_invocation" not in shadow


@pytest.mark.parametrize(
    ("stages", "action", "helper"),
    [
        (COMPUTE, DEMOTE, ""),
        (FRAGMENT, "int status = " + DEMOTE, ""),
        (FRAGMENT, "demote_to_helper_invocation(1u);", ""),
        (FRAGMENT + COMPUTE, "stepDown();", "void stepDown() { " + DEMOTE + " }"),
    ],
)
def test_only_zero_argument_fragment_calls_can_demote(tmp_path, stages, action, helper):
    with pytest.raises(RustLoweringRefused, match="demote_to_helper_invocation"):
        _translate(tmp_path, stages, action, helper)


def test_rust_demote_is_not_an_undeclared_call_escape_for_other_targets(tmp_path):
    with pytest.raises(UndeclaredFunctionError, match="demote_to_helper_invocation"):
        _translate(tmp_path, FRAGMENT, DEMOTE, target="cuda")
