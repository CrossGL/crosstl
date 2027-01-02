"""Work that translating a Metal source must not repeat for every declaration, struct and call.

Large kernel libraries (MLX's ``steel_gemm_*``, ``binary`` and ``scan``) instantiate hundreds of kernels, structs and
member functions. Several passes walked the whole text once per name, or typed every variable of the unit for every
call, so these files ran into the corpus time limit. Each index or lazy view below must give the answer of the plain
walk it replaces.
"""

import itertools
import re

import pytest

import crosstl
from crosstl.backend.Metal import identifier_scan
from crosstl.backend.Metal.crossgl_codegen.member_function_owners import (
    MemberFunctionOwners,
    member_function_owner_prefixes,
)
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.preprocessing.lazy_type_views import LazyTypeView
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

TEXT = r"""
int f(int a) { return f2(a) + f<T>(a); } // f in a comment
/* f and
   g */ const char* s = "f \" g"; char c = 'f'; char d = '\'';
xf.f g_f ::f f; μf fμ f"""


def _walk(code, names):
    """The occurrences ``named_identifiers`` must find, by visiting every character."""
    preprocessor = MetalPreprocessor()
    skipped = preprocessor._find_comment_and_literal_spans(code)
    found, index = [], 0
    while index < len(code):
        span = preprocessor._containing_span(index, skipped)
        if span is not None:
            index = span[1]
        elif code[index].isalpha() or code[index] == "_":
            name, consumed = preprocessor._read_identifier(code, index)
            if name in names:
                found.append((index, name))
            index += consumed
        else:
            index += 1
    return found


@pytest.mark.parametrize("padding", (0, 3000), ids=("short", "long"))
@pytest.mark.parametrize("names", ({"f"}, {"f", "g"}, {"xf", "f2"}, {"missing"}))
def test_named_identifiers_match_a_character_walk(names, padding):
    code = "x " * (padding // 2) + TEXT
    found = [
        (match.start(), match.group())
        for match in identifier_scan.named_identifiers(code, names)
    ]
    assert found == _walk(code, names)


def test_named_identifiers_of_an_open_comment_or_literal():
    for tail in ("/* f", '"f', "// f"):
        matches = identifier_scan.named_identifiers("f " + tail, {"f"})
        assert [match.start() for match in matches] == [0]


@pytest.mark.parametrize("padding", (0, 3000), ids=("short", "long"))
def test_name_scans_see_both_boundaries_and_keep_original_offsets(padding):
    # Position 1 begins inside xf. The same check excludes the suffix of 1.0f.
    code = (
        r"""xf 1.0f foo2x fμ μfoo x_ ::f /*foo*/foo "f \" foo"μ 'f'_ """
        + " " * padding
        + "foo2; // μ\n μ2(f)"
    )
    names = {"f", "foo", "foo2", "μ", "μ2", "_", "1.0f", "::f"}
    matches = list(identifier_scan.named_identifiers(code, names, start=1))
    assert [match.group("name") for match in matches] == [
        "f",
        "foo",
        "μ",
        "_",
        "foo2",
        "μ2",
        "f",
    ]
    for match in matches:
        assert match.string is code
        assert match.pos == 1
        assert match.lastgroup == "name"
        assert match.span("name") == match.span()


def test_long_name_scan_keeps_deep_shared_prefixes_and_skips_open_comments():
    names = ["a" * n for n in range(1, 100)]
    code = " ".join([*names, "a" * 100, "/* a aa"])
    found = identifier_scan.named_identifiers(code, names)
    assert [match.group() for match in found] == names


class _Converter:
    def __init__(self, names, nested=()):
        self.struct_name_map = {name: self.sanitize_identifier(name) for name in names}
        self.nested_struct_types_by_owner = {name: {} for name in nested}

    def sanitize_identifier(self, name):
        return re.sub(r"\W", "_", name)

    def map_struct_name(self, name):
        return self.struct_name_map.get(name, self.sanitize_identifier(name))


STRUCT_NAMES = ("A", "A_b", "A__b", "A<b>", "N::S", "N__S", "Long_name")


@pytest.mark.parametrize(
    "function",
    ("A__m", "A_b__m", "A__b__m", "A_b___m", "N__S__m", "Long_name__", "__m", "A_m"),
)
def test_member_function_owner_is_the_longest_prefix(function):
    converter = _Converter(STRUCT_NAMES, STRUCT_NAMES)
    spellings = {
        owner: {owner, converter.sanitize_identifier(owner)} for owner in STRUCT_NAMES
    }
    matches = [
        (len(spelling), owner)
        for owner, names in spellings.items()
        for spelling in names
        if function.startswith(f"{spelling}__")
    ]
    longest = {
        owner
        for length, owner in matches
        if length == max(size for size, _owner in matches)
    }
    expected = next(iter(longest)) if len(longest) == 1 else None
    owners = MemberFunctionOwners(converter)
    assert owners.lowered(function) == expected
    nested = next(
        (
            owner
            for owner in sorted(STRUCT_NAMES, key=len, reverse=True)
            if any(function.startswith(f"{name}__") for name in spellings[owner])
        ),
        None,
    )
    assert owners.nested(function) == nested


def test_member_function_owners_follow_a_new_struct_map():
    converter = _Converter(("A",))
    owners = MemberFunctionOwners(converter)
    assert owners.lowered("B__m") is None
    converter.struct_name_map = {"B": "B"}
    assert owners.lowered("B__m") == "B"
    assert owners.lowered("A__m") is None


def test_owner_prefixes_include_overlapping_separators():
    assert member_function_owner_prefixes("a___b__c") == ["a___b", "a_", "a"]
    assert member_function_owner_prefixes("plain") == []


def test_truth_of_a_lazy_view_stops_at_the_first_type():
    asked = []

    def entry(name):
        asked.append(name)
        return (name, "int") if name != "none" else None

    assert LazyTypeView(["none", "a", "b", "c"], entry)
    assert asked == ["none", "a"]
    assert not LazyTypeView(["none"], entry)
    assert not LazyTypeView([], entry)


def _library(kernels):
    """Kernels that each have a struct, a member template call and variables of their own."""
    lines = ["#include <metal_stdlib>", "using namespace metal;"]
    for k in range(kernels):
        lines += [
            f"struct Box{k} {{",
            "  using value_t = float; float bias;",
            "  template <typename U> U scale(U v) const { return v * U(bias); }",
            "  float plain(float v) const { return v + bias; }",
            "};",
            f"kernel void run_{k}(device float* out{k} [[buffer(0)]],",
            f"    uint i{k} [[thread_position_in_grid]]) {{",
            f"  Box{k} box{k}; box{k}.bias = 2.0f; Box{k}::value_t in{k} = out{k}[i{k}];",
            f"  out{k}[i{k}] = box{k}.scale(in{k}) + box{k}.plain(in{k});",
            "}",
        ]
    return "\n".join(lines) + "\n"


def _count(monkeypatch, tmp_path, kernels, owner, name):
    calls = itertools.count()
    original = getattr(owner, name)

    def counted(*arguments, **keywords):
        next(calls)
        return original(*arguments, **keywords)

    path = tmp_path / f"library_{kernels}.metal"
    path.write_text(_library(kernels), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, counted)
        output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert output.count("kernel void run_") == kernels
    return next(calls)


@pytest.mark.parametrize(
    "owner,name",
    (
        (MetalPreprocessor, "_resolve_declared_type_at"),
        (MetalPreprocessor, "_struct_field_type_entry_at"),
        (MetalToCrossGLConverter, "map_struct_name"),
    ),
)
def test_work_grows_with_the_source_and_not_with_its_square(
    monkeypatch, tmp_path, owner, name
):
    small = _count(monkeypatch, tmp_path, 8, owner, name)
    large = _count(monkeypatch, tmp_path, 32, owner, name)
    # Four times the source is four times the work; these grew 11 to 15 times.
    assert large <= 6 * small


def test_struct_template_scans_skip_bindings_without_references(monkeypatch):
    source = """
    template <typename T> struct Cell { T value; };
    template <typename T> struct Box { Cell<T> item; };
    // Cell<half> unused;
    const char* label = "Box<int>";
    void f() { int Cell = 0; /* Cell<float> */ }
    """
    p = MetalPreprocessor()

    def unexpected(*args, **kwargs):
        pytest.fail("built a binding table with no struct template use")

    monkeypatch.setattr(p, "_collect_local_integral_constant_bindings", unexpected)
    assert p._materialize_explicit_template_struct_instantiations(source) == source


def test_struct_template_scan_keeps_first_and_later_references():
    source = """
    template <typename T, int N> struct Cell { T data[N]; };
    void first() {
        using Elem = float;
        constexpr int n = 4;
        Cell
          <Elem, n> a;
        Cell<half, 8> b;
    }
    """
    p = MetalPreprocessor()
    result = p._materialize_explicit_template_struct_instantiations(source)
    assert "Cell_float_4 a;" in result
    assert "Cell_half_8 b;" in result
