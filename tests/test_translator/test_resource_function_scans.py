"""Call scans for helpers that return textures and samplers."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import returned_pointers as pointers


def _scans(monkeypatch):
    visits = []
    collect = pointers._called_names

    def counted(node, found):
        if isinstance(node, A.FunctionNode):
            visits.append(node.name)
        collect(node, found)

    monkeypatch.setattr(pointers, "_called_names", counted)
    return visits


@pytest.mark.parametrize(
    "helpers",
    [
        "float sample_value(float x) { return abs(x); }",
        """Texture2D choose(Texture2D t) { return t; }
           float choose(float x) { return x; }""",
        """float choose(float x) { return x; }
           Texture2D choose(Texture2D t) { return t; }""",
    ],
)
def test_no_call_scan_without_a_unique_resource_accessor(monkeypatch, helpers):
    program = parse("shader Resources {" + helpers + "}")
    original = list(program.functions)
    visits = _scans(monkeypatch)
    assert pointers.inline_resource_functions(program) == 0
    assert program.functions == original
    assert not visits


@pytest.mark.parametrize("called", [True, False])
def test_removing_the_last_accessor_needs_a_single_call_scan(monkeypatch, called):
    use = "choose(s)" if called else "s"
    program = parse(f"""shader Resources {{
            Texture2D choose(Texture2D t) {{ return t; }}
            void f(Texture2D s) {{ Texture2D temp = {use}; }}
        }}""")
    visits = _scans(monkeypatch)
    assert pointers.inline_resource_functions(program) == int(called)
    assert [f.name for f in program.functions] == ["f"]
    value = program.functions[0].body.statements[0].initial_value
    assert isinstance(value, A.IdentifierNode)
    assert value.name == "s"
    assert visits == ["choose", "f"]
