"""A source declaration can hide Metal's remove_cv_t, even after a long template body."""

import re

import pytest

from crosstl.backend.Metal.preprocessing import template_parameters
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize(
    "declaration",
    [
        "struct remove_cv_t {};",
        "class /* x */ remove_cv_t;",
        "union\nremove_cv_t final {};",
        "using remove_cv_t /* x */ = int;",
        "typedef ns::nested<int, 2> *remove_cv_t;",
        "typedef void (*fun)(); typedef fun remove_cv_t ;",
        "typedef int x; T remove_cv_t; typedef float remove_cv_t;",
        "typedef int remove_cv_t_more; int remove_cv_t;",
        "typedef struct Alias remove_cv_t;",
        "typedef U remove_cv_t;",
        "mytypedef int remove_cv_t;",
        "λusing remove_cv_t = T;",
        "üclass remove_cv_t;",
        "class remove_cv_tβ;",
        "structremove_cv_t {};",
        "int remove_cv_t = 1;",
        "using X = remove_cv_t<const T>;",
        "// struct remove_cv_t;\n",
        'const char *name = "using remove_cv_t = T;";',
    ],
)
def test_shadow_scan_matches_the_declaration_grammar(declaration):
    code = MetalPreprocessor()._mask_comments_and_literals(declaration)
    expected = re.search(
        r"\b(?:struct|class|union)\s+remove_cv_t\b"
        r"|\busing\s+remove_cv_t\s*="
        r"|\btypedef\b[^;{}]*\bremove_cv_t\s*;",
        code,
    )
    assert template_parameters._declares_cv_alias(code) is (expected is not None)


def test_late_alias_in_a_library_with_repeated_uses():
    code = "using namespace metal;\n" + "".join(
        f"using X{i} = remove_cv_t<int>;\n" for i in range(1024)
    )
    preprocessor = MetalPreprocessor()
    assert preprocessor._metal_unqualified_remove_cv_t_available(code)
    assert not preprocessor._metal_unqualified_remove_cv_t_available(
        code + "typedef unsigned int remove_cv_t;"
    )
