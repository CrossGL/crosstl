"""Repeated parameter names and overlapping call rewrites in materialized Metal functions."""

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


def test_repeated_parameters_have_distinct_bodies_and_shadow_constants(monkeypatch):
    source = "constexpr int n = 17;\n"
    parameters = "int n, thread int (&data)[4]"
    source += "".join(
        f"int f{i}({parameters}) {{ {{ constexpr int n = {i}; data[0] = n; }} return n; }}\n"
        for i in range(12)
    )
    processor = MetalPreprocessor()
    functions = processor._find_non_template_function_definitions(source, [])
    owners = [function.body_span for function in functions]
    assert len(owners) == 12
    split = processor._split_top_level_commas
    reads = []

    def count(text):
        if text == parameters:
            reads.append(text)
        return split(text)

    monkeypatch.setattr(processor, "_split_top_level_commas", count)
    bindings = processor._collect_local_integral_constant_bindings(
        source, owners, include_file_scope=True
    )
    assert reads == [parameters]
    assert isinstance(bindings["n"], tuple)
    assert isinstance(bindings["data"], tuple)
    for i in reversed(range(len(owners))):
        start, end = owners[i]
        inner = source.index("data[0]", start)
        assert bindings.visible_at(inner)["n"].value == str(i)
        values = bindings.visible_at(end - 1)
        assert values["n"].unresolved
        assert values["n"].scope_start == values["data"].scope_start == start
        assert bindings.visible_at(end)["n"].value == "17"


def test_call_rewrites_keep_ties_nested_edits_and_open_boundaries():
    source = "".join(f"int {name}(int x){{return op(x);}}\n" for name in "abcd")
    processor = MetalPreprocessor()
    functions = processor._find_non_template_function_definitions(source, [])
    first, second, third, fourth = (
        source.index("int x", function.span[0]) for function in functions
    )
    a, b, c, d = (source.index("op(x)", i) for i in (first, second, third, fourth))
    # The first edit at the same offset wins. Neither a nested replacement
    # nor the second edit at that position should reintroduce x.
    calls = [
        (c, c + 5, "42"),
        (a, a + 5, "42"),
        (a + 3, a + 4, "x"),
        (d, d + 5, "x"),
        (a, a + 5, "x"),
        (d, d + 5, "42"),
        (b, b + 5, "42"),
    ]
    edits = [
        # An earlier enclosing edit still overlaps b after the shorter edit ends.
        (second - 5, second + 2, ""),
        (second - 3, second - 1, ""),
        (first - 1, first, ""),
        (first + 5, first + 6, ""),
        (third - 1, third, ""),
    ]
    result = processor._preserve_rewritten_function_parameter_usage(
        source, calls, [], edits + calls
    )
    assert result == [
        (first, first + 5, "int x [[maybe_unused]]"),
        (third, third + 5, "int x [[maybe_unused]]"),
    ]


def test_only_nonempty_rewrites_contained_in_a_body_affect_its_parameters():
    source = "int a(int x){return x;} int b(int x){return x;}"
    processor = MetalPreprocessor()
    first, second = processor._find_non_template_function_definitions(source, [])
    start, end = first.body_span
    other, limit = second.body_span
    calls = [
        (other, limit + 1, "return 7;"),
        (other - 1, limit, "return 7;"),
        (other, other, "return 7;"),
        (start, end, "return 7;"),
    ]
    assert processor._preserve_rewritten_function_parameter_usage(
        source, calls, [], []
    ) == [(6, 11, "int x [[maybe_unused]]")]
