"""Faster Metal source scans return exactly what the scans they replaced returned.

Each reference below is the previous implementation, kept verbatim, and is
compared with the current one on generated C++-like text full of the characters
the scanners treat specially.
"""

import random
import re

import pytest

from crosstl.backend.Metal.identifier_index import (
    called_identifiers,
    identifier_index,
    mentioned_identifiers,
)
from crosstl.backend.Metal.preprocessing.support import (
    _keyword_before,
    _MetalFreeOperatorDefinition,
)
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.project.pipeline import _canonical_metal_function_fingerprint_text

FRAGMENTS = [
    "int",
    "for",
    "xfor",
    "for_",
    "typename",
    "template",
    "x",
    "_y",
    "\u00e9t\u00e9",
    "\u00b2",
    "12",
    " ",
    "  ",
    "\t",
    "\n",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    ";",
    ",",
    "=",
    "<",
    ">",
    "::",
    "/",
    "*",
    '"a;{"',
    '"esc\\";"',
    "'b'",
    "// c;{\n",
    "/* d; } */",
    "#pragma once\n",
]


def generated_sources(seed, count=300, length=40):
    rng = random.Random(seed)
    for _ in range(count):
        yield "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(0, length)))


def reference_iter_simple_declarations(preprocessor, body):
    statements = []
    i = 0
    n = len(body)
    segment_start = 0
    paren_depth = 0
    while i < n:
        ch = body[i]
        if ch in "\"'":
            _literal, consumed = preprocessor._read_string(body, i)
            i += consumed
            continue
        if body.startswith("//", i):
            end = body.find("\n", i)
            i = n if end == -1 else end + 1
            segment_start = i
            continue
        if body.startswith("/*", i):
            end = body.find("*/", i + 2)
            i = n if end == -1 else end + 2
            segment_start = i
            continue
        if ch == "(":
            preceding = body[segment_start:i]
            if re.search(r"\bfor\s*$", preceding):
                close = preprocessor._find_matching_delimiter(body, i, "(", ")")
                if close is not None:
                    header = body[i + 1 : close]
                    first_clause = header.split(";", 1)[0]
                    statements.append(first_clause)
                    i = close + 1
                    segment_start = i
                    continue
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue
        if paren_depth == 0 and ch == "{":
            _declarator, initializer = preprocessor._split_top_level_assignment(
                body[segment_start:i]
            )
            if initializer is not None:
                close = preprocessor._find_matching_delimiter(body, i, "{", "}")
                if close is not None:
                    i = close + 1
                    continue
        if paren_depth == 0 and ch in ";{}":
            statements.append(body[segment_start:i])
            i += 1
            segment_start = i
            continue
        i += 1
    if segment_start < n:
        statements.append(body[segment_start:n])
    return statements


def reference_read_identifier(text, start):
    i = start
    while i < len(text) and (text[i].isalnum() or text[i] == "_"):
        i += 1
    return text[start:i], i - start


@pytest.mark.parametrize("seed", range(4))
def test_simple_declaration_scan_matches_reference(seed):
    preprocessor = MetalPreprocessor()
    for source in generated_sources(seed):
        assert preprocessor._iter_simple_declarations(
            source
        ) == reference_iter_simple_declarations(preprocessor, source), source


@pytest.mark.parametrize("keyword", ["for", "typename"])
def test_trailing_keyword_search_matches_regex(keyword):
    pattern = re.compile(rf"\b{keyword}\s*$")
    for source in generated_sources(len(keyword), count=200, length=12):
        for start in range(len(source) + 1):
            for end in range(start, len(source) + 1):
                match = pattern.search(source[start:end])
                expected = None if match is None else start + match.start()
                assert _keyword_before(source, start, end, keyword) == expected, (
                    source,
                    start,
                    end,
                )


def test_identifier_read_matches_character_loop():
    preprocessor = MetalPreprocessor()
    for source in generated_sources(7, count=200):
        for start in range(-min(2, len(source)), len(source) + 2):
            assert preprocessor._read_identifier(
                source, start
            ) == reference_read_identifier(source, start)


def reference_identifiers(preprocessor, code, spans, start, end):
    i = start
    while i < end:
        if code[i] in "\"'":
            i += preprocessor._read_string(code, i)[1]
        elif code.startswith("//", i):
            line_end = code.find("\n", i)
            i = end if line_end == -1 else line_end + 1
        elif code.startswith("/*", i):
            close = code.find("*/", i + 2)
            i = end if close == -1 else close + 2
        elif code[i].isalpha() or code[i] == "_":
            name, consumed = reference_read_identifier(code, i)
            if not any(first <= i < last for first, last in spans):
                yield i, name
            i += consumed
        else:
            i += 1


@pytest.mark.parametrize("seed", range(3))
def test_identifier_index_matches_a_character_scan(seed):
    rng = random.Random(seed)
    preprocessor = MetalPreprocessor()
    for source in generated_sources(seed + 11):
        index = identifier_index(source)
        found = list(reference_identifiers(preprocessor, source, [], 0, len(source)))
        assert list(zip(index.starts, index.names)) == found
        assert mentioned_identifiers(source) == {name for _, name in found}
        assert called_identifiers(source) == tuple(
            (name, start)
            for start, name in found
            if source[start + len(name) :].lstrip().startswith("(")
        )
        # Spans of declarations start and end at identifiers here, as the preprocessor's do between tokens.
        places = [start for start, _ in found] + [len(source)]
        spans = [sorted(rng.choices(places, k=2)) for _ in range(rng.randint(0, 4))]
        start, end = sorted(rng.choices(places, k=2))
        within = list(reference_identifiers(preprocessor, source, spans, start, end))
        assert list(index.outside(spans, start, end)) == within
        visible = index.outside_ranges(spans)
        assert list(visible(start, end)) == within
        assert list(visible(0, len(source))) == list(index.outside(spans))
        names = {"for", "x", "missing"}
        assert index.places(names, start, end) == [
            (place, name)
            for place, name in found
            if name in names and start <= place < end
        ]


def test_nested_argument_scans_keep_the_enclosing_exclusion():
    source = "a b c d e f g h i"
    index = identifier_index(source)
    spans = [(6, 7), (2, 12), (4, 5), (14, 16), (2, 8), (8, 8)]
    visible = index.outside_ranges(spans)
    assert list(visible(8, 17)) == [(12, "g"), (16, "i")]
    assert list(visible(1, 12)) == []
    assert list(visible(0, 2)) == [(0, "a")]
    assert list(visible(12, 14)) == [(12, "g")]
    assert list(visible(0, 17)) == list(index.outside(spans))


def reference_read_string(text, start):
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == text[start]:
            return text[start : i + 1], i - start + 1
        i += 1
    return text[start:], len(text) - start


def reference_strip_metal_attributes(text):
    result = ""
    i = 0
    while i < len(text):
        if text.startswith("[[", i):
            end = text.find("]]", i + 2)
            if end == -1:
                break
            i = end + 2
            continue
        result += text[i]
        i += 1
    return result


def test_literals_and_attributes_are_read_like_the_character_loops():
    preprocessor = MetalPreprocessor()
    rng = random.Random(5)
    pieces = ['"', "'", "\\", "a", "[", "]", "[[", "]]", "\n", "b c"]
    for _ in range(2000):
        text = "".join(rng.choices(pieces, k=rng.randint(1, 12)))
        assert preprocessor._strip_metal_attributes(
            text
        ) == reference_strip_metal_attributes(text), text
        for quote in "\"'":
            source = quote + text
            assert preprocessor._read_string(source, 0) == reference_read_string(
                source, 0
            ), source


@pytest.mark.parametrize(
    "same",
    [
        "int f ( ) { return a+++b ; } // end",
        "int f(){return a ++ /* add */ + b;}",
        "int\nf()\n{\n  return a++ + b;\n}",
    ],
)
def test_function_fingerprints_ignore_layout_only(same):
    fingerprint = _canonical_metal_function_fingerprint_text
    assert fingerprint(same) == fingerprint("int f() { return a++ + b; }")
    for other in (
        "int f() { return a + ++b; }",
        "int f() { return a++ + 'b'; }",
        "int f() { return a++ + 1.5e+3; }",
        "int f() { return a++ + 1.5e + 3; }",
    ):
        assert fingerprint(same) != fingerprint(other)
    assert fingerprint('" a"') != fingerprint('"a"')
    assert fingerprint("1.5e+3") != fingerprint("1.5e + 3")


def test_constexpr_index_is_shared_but_its_containers_are_not():
    preprocessor = MetalPreprocessor()
    source = (
        "constexpr int twice(int value) { return value * 2; }\n"
        "template <int N> constexpr int scaled() { return N * 3; }\n"
    )
    first = preprocessor._static_constexpr_function_index(source)
    assert sorted(first) == ["scaled", "twice"]
    first["twice"].clear()
    first.pop("scaled")
    second = preprocessor._static_constexpr_function_index(source)
    assert sorted(second) == ["scaled", "twice"]
    assert len(second["twice"]) == 1


def reference_find_free_operator_definitions(preprocessor, code):
    definitions = []
    ignored = preprocessor._find_comment_and_literal_spans(code)
    preprocessor._find_namespace_spans(code)
    anonymous_namespace_spans = preprocessor._source_analysis(
        code
    ).anonymous_namespace_spans
    operator_re = re.compile(
        r"\boperator\s*(?P<operator>==|!=|<=|>=|[+\-*/%]=|[+\-*/%<>])\s*\("
    )
    cursor = 0
    while True:
        template_match = re.search(r"\btemplate\s*<", code[cursor:])
        if template_match is None:
            break
        template_start = cursor + template_match.start()
        cursor = template_start + len("template")
        if preprocessor._containing_span(template_start, ignored) is not None:
            continue
        angle_start = code.find("<", template_start, cursor + 4)
        angle_end = preprocessor._find_matching_template_param_angle(code, angle_start)
        if angle_end is None:
            continue
        operator_match = operator_re.search(code, angle_end + 1)
        if operator_match is None:
            cursor = angle_end + 1
            continue
        declaration_prefix = code[angle_end + 1 : operator_match.start()]
        if any(token in declaration_prefix for token in (";", "{", "}")):
            cursor = angle_end + 1
            continue
        parameter_open = code.find("(", operator_match.start(), operator_match.end())
        parameter_close = preprocessor._find_matching_delimiter(
            code, parameter_open, "(", ")"
        )
        if parameter_close is None:
            cursor = operator_match.end()
            continue
        body_open = code.find("{", parameter_close + 1)
        declaration_end = code.find(";", parameter_close + 1)
        if body_open == -1 or (declaration_end != -1 and declaration_end < body_open):
            cursor = parameter_close + 1
            continue
        body_end = preprocessor._find_matching_brace(code, body_open)
        if body_end is None:
            cursor = body_open + 1
            continue
        parameters = code[parameter_open + 1 : parameter_close]
        parameter_types = tuple(preprocessor._parameter_declared_types(parameters))
        if len(parameter_types) not in {1, 2} or any(
            parameter_type is None for parameter_type in parameter_types
        ):
            cursor = body_end
            continue
        template_text = code[angle_start + 1 : angle_end]
        template_records = preprocessor._parse_template_parameter_list(template_text)
        template_parameters = tuple(
            record.name for record in template_records if record.name
        )
        constraints = tuple(
            record.constraint_text
            for record in template_records
            if record.constraint_text
        )
        return_type = re.sub(
            r"\b(?:constexpr|consteval|inline|static|friend)\b",
            " ",
            declaration_prefix,
        )
        return_type = preprocessor._normalize_template_argument_text(return_type)
        if not return_type or not template_parameters:
            cursor = body_end
            continue
        definitions.append(
            _MetalFreeOperatorDefinition(
                operator=operator_match.group("operator"),
                template_text=template_text,
                template_parameters=template_parameters,
                template_constraints=constraints,
                return_type=return_type,
                parameters=parameters,
                parameter_types=parameter_types,
                body=code[body_open + 1 : body_end - 1],
                span=(template_start, body_end),
                internal_linkage=bool(
                    re.search(
                        r"\bstatic\b",
                        preprocessor._mask_comments_and_literals(declaration_prefix),
                    )
                )
                or any(
                    start <= template_start < end
                    for start, end in anonymous_namespace_spans
                ),
            )
        )
        cursor = body_end
    return definitions


def reference_reject_unresolved_temporary_functor_calls(
    preprocessor, code, structs_by_name, template_declaration_spans
):
    ignored_spans = sorted(
        preprocessor._find_comment_and_literal_spans(code) + template_declaration_spans
    )
    cursor = 0
    while cursor < len(code):
        ignored = preprocessor._containing_span(cursor, ignored_spans)
        if ignored is not None:
            cursor = ignored[1]
            continue
        if not (code[cursor].isalpha() or code[cursor] == "_"):
            cursor += 1
            continue
        ident, consumed = preprocessor._read_identifier(code, cursor)
        ident_end = cursor + consumed
        if ident == "operator":
            cursor = ident_end
            continue
        constructor_start = ident_end
        while constructor_start < len(code) and code[constructor_start].isspace():
            constructor_start += 1
        temporary = preprocessor._temporary_functor_call(code, constructor_start)
        struct = structs_by_name.get(ident)
        if (
            temporary is not None
            and preprocessor._temporary_functor_is_candidate(code, cursor, temporary)
            and (
                struct is None
                or not (
                    struct.has_operator_call
                    or "operator()" in struct.member_prototype_names
                )
            )
        ):
            preprocessor._raise_temporary_functor_error(
                code,
                ident,
                cursor,
                temporary,
                reason="temporary-functor-type-unresolved",
                detail=(
                    "the temporary type does not resolve to a concrete struct "
                    "with operator()"
                ),
            )
        cursor = ident_end


OPERATOR_FRAGMENTS = [
    "template <typename T> ",
    "template<class U>",
    "template < typename T, int N > ",
    "T ",
    "U ",
    "static ",
    "inline ",
    "bool ",
    "operator+",
    "operator ==",
    "operator<",
    "operator*=",
    "operator",
    "(T a, T b) ",
    "(U a) ",
    "(thread T& a, int b)",
    "()",
    "(",
    ")",
    "{ return a; }",
    "{ return T(a + b); }",
    "{",
    "}",
    ";",
    " ",
    "\n",
    "<",
    ">",
    "x",
    "// operator+(T a) {\n",
    "/* template <typename T> */",
    '"template <"',
    "namespace { ",
]

FUNCTOR_FRAGMENTS = [
    "F",
    "Fn",
    "_g",
    "return",
    "operator",
    "template",
    "\u00e9t\u00e9",
    "\u00b2",
    "1e5f",
    "12",
    "{}",
    "{1}",
    "()",
    "(x)",
    "(a, b)",
    "(*Fn)",
    " ",
    "\n",
    "::",
    ";",
    "(",
    ")",
    "{",
    "}",
    "// F{}(x)\n",
    "/* F()(y) */",
    '"F{}(z)"',
    "'c'",
]


def generated_from(fragments, seed, count, length):
    rng = random.Random(seed)
    for _ in range(count):
        yield "".join(rng.choice(fragments) for _ in range(rng.randint(0, length)))


def outcome(call):
    try:
        return "returned", call()
    except Exception as error:  # the refusal text is part of the result
        return type(error).__name__, str(error)


@pytest.mark.parametrize("seed", range(4))
def test_free_operator_scan_matches_reference(seed):
    found = 0
    for source in generated_from(OPERATOR_FRAGMENTS, seed, count=300, length=24):
        expected = outcome(
            lambda: reference_find_free_operator_definitions(
                MetalPreprocessor(), source
            )
        )
        actual = outcome(
            lambda: MetalPreprocessor()._find_free_operator_definitions(source)
        )
        assert actual == expected, source
        found += expected[0] == "returned" and len(expected[1])
    assert found


def test_free_operator_scan_stops_at_the_declaration_break():
    source = (
        "template <typename T> T twice(T a);\n"
        "template <typename T> T operator+(T a, T b) { return a; }\n"
        "template <typename T> struct S { int x; };\n"
        "bool operator==(int a, int b) { return true; }\n"
        "template <class U> static U operator*=(U a, U b) { return a; }\n"
    )
    expected = reference_find_free_operator_definitions(MetalPreprocessor(), source)
    actual = MetalPreprocessor()._find_free_operator_definitions(source)
    assert actual == expected
    assert [definition.operator for definition in actual] == ["+", "*="]


@pytest.mark.parametrize("seed", range(4))
def test_temporary_functor_scan_matches_reference(seed):
    rng = random.Random(seed)
    refused = 0
    for source in generated_from(FUNCTOR_FRAGMENTS, seed + 21, count=300, length=30):
        spans = []
        for _ in range(rng.randint(0, 3)):
            start = rng.randint(0, len(source))
            spans.append((start, rng.randint(start, len(source))))
        spans.sort()
        expected = outcome(
            lambda: reference_reject_unresolved_temporary_functor_calls(
                MetalPreprocessor(), source, {}, list(spans)
            )
        )
        actual = outcome(
            lambda: MetalPreprocessor()._reject_unresolved_temporary_functor_calls(
                source, {}, list(spans)
            )
        )
        assert actual == expected, (source, spans)
        refused += expected[0] != "returned"
    assert refused
